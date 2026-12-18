#!/usr/bin/env python3
"""
Downstream FCoTNet (Feature-Coupled CNN-Transformer Network) Training,
Evaluation & Paper Ablation Script (`fcotnet_osteoporosis.py`).

Consumes clean (`skip == 0`) per-vertebra crops from `radiographic_grabcut.py`
(or `grabcut_lumos_segmentation.py`) and clinical labels from `lumos_clinical_data.xlsx`,
trains FCoTNet at the per-vertebra level, and aggregates clean vertebrae into
per-patient Normal / Osteopenia / Osteoporosis predictions.

Supports paper ablation modes:
  - `dual_clean`   : Dual-View (AP + LAT) + Clean (`skip == 0`) [Proposed Full Pipeline]
  - `lat_clean`    : LAT-only + Clean (`skip == 0`)
  - `ap_clean`     : AP-only + Clean (`skip == 0`)
  - `dual_unscreened` : Dual-View without implant/cement exclusion (`skip == 0` and `skip == 1`)

Usage:
  python fcotnet_osteoporosis.py --inferenced-root /nas_hcfc/debanshu001/Loc_LUMOS/Inferenced_LUMOS --epochs 60
  python fcotnet_osteoporosis.py --inferenced-root /nas_hcfc/debanshu001/Loc_LUMOS/Inferenced_LUMOS --run-ablations
"""

import argparse
import csv
import json
import random
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from configs.default_config import REMOTE_BASE_DIR
from models.backbones import MultiScaleBackbone, normalize_arch_name
from train_predict_osteoporosis import (
    CLASS_NAMES,
    LEVEL_TO_IDX,
    compute_classification_metrics,
    evaluate_vertebra_and_patient_level,
    find_clinical_xlsx,
    parse_lumos_clinical_xlsx,
    seed_everything,
    split_patients_stratified,
)


class FCoTNetDataset(Dataset):
    """Flexible dataset supporting Dual-View, LAT-only, AP-only, and Radiographic GrabCut crops."""

    def __init__(
        self,
        items: List[Dict[str, Any]],
        view_mode: str = "dual",
        img_size: int = 224,
        is_train: bool = False,
    ) -> None:
        self.items = items
        self.view_mode = view_mode  # 'dual', 'lat', 'ap'
        self.img_size = img_size
        self.is_train = is_train

    def __len__(self) -> int:
        return len(self.items)

    def _read_crop(self, p_str: str) -> np.ndarray:
        if p_str and Path(p_str).is_file():
            img = cv2.imread(p_str, cv2.IMREAD_GRAYSCALE)
            if img is not None:
                if img.shape != (self.img_size, self.img_size):
                    img = cv2.resize(img, (self.img_size, self.img_size), interpolation=cv2.INTER_AREA)
                return img
        return np.zeros((self.img_size, self.img_size), dtype=np.uint8)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        it = self.items[idx]
        lat_m = self._read_crop(it.get("lat_crop_masked_path", ""))
        ap_m = self._read_crop(it.get("ap_crop_masked_path", ""))
        lat_r = self._read_crop(it.get("lat_crop_path", ""))
        ap_r = self._read_crop(it.get("ap_crop_path", ""))

        if self.view_mode == "lat":
            c0 = lat_m.astype(np.float32) / 255.0
            c1 = lat_r.astype(np.float32) / 255.0
            c2 = np.abs(c1 - c0)
        elif self.view_mode == "ap":
            c0 = ap_m.astype(np.float32) / 255.0
            c1 = ap_r.astype(np.float32) / 255.0
            c2 = np.abs(c1 - c0)
        else:
            if np.max(ap_m) == 0 and np.max(lat_m) > 0:
                ap_m, ap_r = lat_m.copy(), lat_r.copy()
            elif np.max(lat_m) == 0 and np.max(ap_m) > 0:
                lat_m, lat_r = ap_m.copy(), ap_r.copy()
            c0 = lat_m.astype(np.float32) / 255.0
            c1 = ap_m.astype(np.float32) / 255.0
            c2 = 0.5 * (lat_r.astype(np.float32) + ap_r.astype(np.float32)) / 255.0

        stack = np.stack([c0, c1, c2], axis=0)

        if self.is_train:
            if random.random() < 0.5:
                angle = random.uniform(-8.0, 8.0)
                scale = random.uniform(0.94, 1.06)
                M = cv2.getRotationMatrix2D((self.img_size * 0.5, self.img_size * 0.5), angle, scale)
                for c in range(3):
                    stack[c] = cv2.warpAffine(
                        stack[c], M, (self.img_size, self.img_size), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101
                    )
            if random.random() < 0.5:
                stack = np.clip(stack * random.uniform(0.92, 1.08) + random.uniform(-0.04, 0.04), 0.0, 1.0)

        mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)[:, None, None]
        std = np.array([0.229, 0.224, 0.225], dtype=np.float32)[:, None, None]
        stack = (stack - mean) / std

        return {
            "image": torch.from_numpy(stack.astype(np.float32)),
            "level_idx": torch.tensor(it["level_idx"], dtype=torch.long),
            "label": torch.tensor(it["class_id"], dtype=torch.long),
            "t_value": torch.tensor(float(it["t_value"]), dtype=torch.float32),
            "patient_id": it["patient_id"],
            "level": it["level"],
        }


class FeatureCouplingBlock(nn.Module):
    """Couples local CNN trabecular features with global Transformer self-attention tokens."""

    def __init__(self, dim: int = 192, num_heads: int = 4, dropout: float = 0.15) -> None:
        super().__init__()
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=dim,
            nhead=num_heads,
            dim_feedforward=dim * 2,
            dropout=dropout,
            activation="gelu",
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=2)
        self.cross_attn = nn.MultiheadAttention(embed_dim=dim, num_heads=num_heads, dropout=dropout)
        self.norm = nn.LayerNorm(dim)

    def forward(self, cnn_feat_map: torch.Tensor, level_token: torch.Tensor) -> torch.Tensor:
        # cnn_feat_map: (B, C, H, W)
        b, c, h, w = cnn_feat_map.shape
        tokens = cnn_feat_map.flatten(2).permute(2, 0, 1)  # (S, B, C)
        lvl_tok = level_token.unsqueeze(0)                  # (1, B, C)
        seq = torch.cat([lvl_tok, tokens], dim=0)           # (1+S, B, C)
        trans_out = self.transformer(seq)
        coupled, _ = self.cross_attn(trans_out[:1], tokens, tokens)
        fused = self.norm(trans_out[0] + coupled.squeeze(0))
        return fused


class FCoTNet(nn.Module):
    """Feature-Coupled CNN-Transformer Network for Vertebral Osteoporosis Classification."""

    def __init__(self, arch: str = "efficientnet_b0", embed_dim: int = 192, pretrained: bool = True) -> None:
        super().__init__()
        self.arch = normalize_arch_name(arch)
        self.backbone = MultiScaleBackbone(arch=self.arch, pretrained=pretrained)
        c3 = self.backbone.out_channels[2]
        c4 = self.backbone.out_channels[3]

        self.proj_c3 = nn.Sequential(nn.Conv2d(c3, embed_dim, kernel_size=1), nn.GELU())
        self.proj_c4 = nn.Sequential(nn.Conv2d(c4, embed_dim, kernel_size=1), nn.GELU())
        self.level_embed = nn.Embedding(4, embed_dim)
        self.coupling = FeatureCouplingBlock(dim=embed_dim, num_heads=4, dropout=0.15)

        self.classifier = nn.Sequential(
            nn.Linear(embed_dim * 2, 192),
            nn.LayerNorm(192),
            nn.GELU(),
            nn.Dropout(0.25),
            nn.Linear(192, 3),
        )
        self.t_regressor = nn.Linear(embed_dim * 2, 1)

    def forward(self, x: torch.Tensor, level_idx: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        feats = self.backbone(x)
        f3 = self.proj_c3(feats[2])
        f4 = self.proj_c4(feats[3])
        lvl_tok = self.level_embed(level_idx)

        coupled = self.coupling(f4, lvl_tok)
        local_pool = F.adaptive_avg_pool2d(f3, 1).flatten(1)
        rep = torch.cat([coupled, local_pool], dim=1)
        return self.classifier(rep), self.t_regressor(rep).squeeze(-1)


def gather_items_for_mode(
    inf_root: Path,
    clinical_map: Dict[str, Dict[str, Any]],
    include_skipped: bool = False,
) -> Tuple[List[Dict[str, Any]], Dict[str, List[str]]]:
    """Build per-vertebra items preferring `radiographic_grabcut` crops, falling back to `grabcut`."""
    manifest_csv = inf_root / "patient_level_skip_manifest.csv"
    skip_map: Dict[Tuple[str, str], int] = {}
    skipped_by_patient: Dict[str, List[str]] = {}
    if manifest_csv.is_file():
        with open(manifest_csv, "r", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                sk = int(r.get("skip", 0) or 0)
                skip_map[(r["patient_id"], r["level"])] = sk
                if sk == 1 and not include_skipped:
                    skipped_by_patient.setdefault(r["patient_id"], []).append(r["level"])

    items: List[Dict[str, Any]] = []
    for pid, clin in sorted(clinical_map.items()):
        for k in (1, 2, 3, 4):
            lvl = f"L{k}"
            sk = skip_map.get((pid, lvl), 0)
            if sk == 1 and not include_skipped:
                continue

            # Check Radiographic GrabCut crops first, then standard GrabCut crops
            lat_rgc = inf_root / "LAT" / "radiographic_grabcut" / "crops_clean" / f"{pid}_2_{lvl}.png"
            ap_rgc = inf_root / "AP" / "radiographic_grabcut" / "crops_clean" / f"{pid}_1_{lvl}.png"

            sub_dir = "crops_skipped" if sk == 1 else "crops_clean"
            lat_gc = inf_root / "LAT" / "grabcut" / sub_dir / f"{pid}_lat_{lvl}.png"
            lat_gc_m = inf_root / "LAT" / "grabcut" / sub_dir / f"{pid}_lat_{lvl}_masked.png"
            ap_gc = inf_root / "AP" / "grabcut" / sub_dir / f"{pid}_ap_{lvl}.png"
            ap_gc_m = inf_root / "AP" / "grabcut" / sub_dir / f"{pid}_ap_{lvl}_masked.png"

            lat_m_path = lat_rgc if lat_rgc.is_file() else lat_gc_m
            ap_m_path = ap_rgc if ap_rgc.is_file() else ap_gc_m
            lat_r_path = lat_gc if lat_gc.is_file() else lat_m_path
            ap_r_path = ap_gc if ap_gc.is_file() else ap_m_path

            if not (lat_m_path.is_file() or ap_m_path.is_file()):
                continue

            items.append(
                {
                    "patient_id": pid,
                    "level": lvl,
                    "level_idx": LEVEL_TO_IDX[lvl],
                    "class_id": int(clin["class_id"]),
                    "label": clin["label"],
                    "t_value": float(clin["level_t"].get(lvl, clin["t_value"])),
                    "lat_crop_masked_path": str(lat_m_path),
                    "ap_crop_masked_path": str(ap_m_path),
                    "lat_crop_path": str(lat_r_path),
                    "ap_crop_path": str(ap_r_path),
                }
            )
    return items, skipped_by_patient


def run_single_experiment(
    exp_name: str,
    view_mode: str,
    include_skipped: bool,
    inf_root: Path,
    clinical_map: Dict[str, Dict[str, Any]],
    out_dir: Path,
    args: argparse.Namespace,
    device: torch.device,
) -> Dict[str, Any]:
    seed_everything(args.seed)
    exp_dir = out_dir / exp_name
    exp_dir.mkdir(parents=True, exist_ok=True)

    items, skipped_by_patient = gather_items_for_mode(inf_root, clinical_map, include_skipped=include_skipped)
    if not items:
        raise RuntimeError(f"[{exp_name}] No vertebra crops found in {inf_root}")

    train_items, val_items, test_items = split_patients_stratified(items, seed=args.seed)
    nw = 0 if sys.platform.startswith("win") else args.num_workers

    train_ds = FCoTNetDataset(train_items, view_mode=view_mode, img_size=args.img_size, is_train=True)
    val_ds = FCoTNetDataset(val_items, view_mode=view_mode, img_size=args.img_size, is_train=False)
    test_ds = FCoTNetDataset(test_items, view_mode=view_mode, img_size=args.img_size, is_train=False)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=nw)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=nw)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False, num_workers=nw)

    cls_counts = np.bincount([it["class_id"] for it in train_items], minlength=3).astype(np.float32)
    cls_weights = torch.tensor(float(cls_counts.sum()) / (3.0 * np.maximum(cls_counts, 1.0)), device=device)

    model = FCoTNet(arch=args.arch, pretrained=True).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, args.epochs), eta_min=args.lr * 0.02)

    best_score = -1.0
    best_ckpt = exp_dir / "best_fcotnet.pt"

    print(f"\n>>> Running FCoTNet [{exp_name}] | Train={len(train_items)}, Val={len(val_items)}, Test={len(test_items)}")
    for epoch in range(1, args.epochs + 1):
        model.train()
        tot_loss, nb = 0.0, 0
        for batch in train_loader:
            imgs = batch["image"].to(device)
            lvl_idx = batch["level_idx"].to(device)
            labels = batch["label"].to(device)
            t_vals = batch["t_value"].to(device)

            optimizer.zero_grad()
            logits, t_pred = model(imgs, lvl_idx)
            loss = F.cross_entropy(logits, labels, weight=cls_weights) + 0.15 * F.smooth_l1_loss(t_pred, t_vals)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            tot_loss += float(loss.item())
            nb += 1
        scheduler.step()

        val_eval, _, _ = evaluate_vertebra_and_patient_level(model, val_loader, device, skipped_by_patient)
        p_acc = val_eval["patient_level"]["accuracy_pct"]
        p_f1 = val_eval["patient_level"]["macro_f1_pct"]
        score = 0.6 * p_f1 + 0.4 * p_acc
        if score >= best_score:
            best_score = score
            torch.save({"epoch": epoch, "model_state_dict": model.state_dict()}, best_ckpt)

        if epoch == 1 or epoch % 10 == 0 or epoch == args.epochs:
            print(f"  [{exp_name}] Ep {epoch:03d}/{args.epochs:03d} | loss={tot_loss/max(nb,1):.4f} | Val Pat Acc={p_acc:.2f}% | Macro-F1={p_f1:.2f}%", flush=True)

    try:
        ck = torch.load(best_ckpt, map_location=device, weights_only=False)
    except TypeError:
        ck = torch.load(best_ckpt, map_location=device)
    model.load_state_dict(ck["model_state_dict"])

    test_eval, test_pat_rows, test_vert_rows = evaluate_vertebra_and_patient_level(model, test_loader, device, skipped_by_patient)
    for fname, rows in (("fcotnet_per_patient_predictions.csv", test_pat_rows), ("fcotnet_per_vertebra_predictions.csv", test_vert_rows)):
        if rows:
            with open(exp_dir / fname, "w", encoding="utf-8", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
                w.writeheader()
                w.writerows(rows)

    with open(exp_dir / "fcotnet_evaluation_report.json", "w", encoding="utf-8") as f:
        json.dump(test_eval, f, indent=2)

    pm = test_eval["patient_level"]
    vm = test_eval["vertebra_level"]
    return {
        "experiment": exp_name,
        "view_mode": view_mode,
        "clean_screened_only": int(not include_skipped),
        "test_patients": pm["num_samples"],
        "patient_acc_pct": pm["accuracy_pct"],
        "patient_macro_f1_pct": pm["macro_f1_pct"],
        "vertebra_acc_pct": vm["accuracy_pct"],
        "vertebra_macro_f1_pct": vm["macro_f1_pct"],
        "normal_f1": pm["per_class"]["Normal"]["f1"],
        "osteopenia_f1": pm["per_class"]["Osteopenia"]["f1"],
        "osteoporosis_f1": pm["per_class"]["Osteoporosis"]["f1"],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Downstream FCoTNet Training, Evaluation & Ablation Runner.")
    parser.add_argument("--inferenced-root", type=str, default=str(REMOTE_BASE_DIR / "Inferenced_LUMOS"))
    parser.add_argument("--clinical-xlsx", type=str, default=None)
    parser.add_argument("--arch", type=str, default="efficientnet_b0")
    parser.add_argument("--mode", type=str, default="dual_clean", choices=["dual_clean", "lat_clean", "ap_clean", "dual_unscreened"])
    parser.add_argument("--run-ablations", action="store_true", help="Run all 4 paper ablations and generate fcotnet_ablation_table.csv.")
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--img-size", type=int, default=224)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default=None)
    args = parser.parse_args()

    inf_root = Path(args.inferenced_root).resolve()
    out_dir = inf_root / "fcotnet_osteoporosis"
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device if args.device else ("cuda" if torch.cuda.is_available() else "cpu"))

    xlsx_path = find_clinical_xlsx(inf_root, args.clinical_xlsx)
    clinical_map = parse_lumos_clinical_xlsx(xlsx_path)

    modes = (
        [
            ("dual_clean", "dual", False),
            ("lat_clean", "lat", False),
            ("ap_clean", "ap", False),
            ("dual_unscreened", "dual", True),
        ]
        if args.run_ablations
        else [
            (
                args.mode,
                "lat" if args.mode == "lat_clean" else ("ap" if args.mode == "ap_clean" else "dual"),
                args.mode == "dual_unscreened",
            )
        ]
    )

    table_rows = []
    for exp_name, v_mode, inc_skip in modes:
        res = run_single_experiment(exp_name, v_mode, inc_skip, inf_root, clinical_map, out_dir, args, device)
        table_rows.append(res)

    table_csv = out_dir / "fcotnet_ablation_table.csv"
    with open(table_csv, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(table_rows[0].keys()))
        w.writeheader()
        w.writerows(table_rows)

    print("\n" + "=" * 92)
    print(f"{'Experiment':<18} | {'Pat Acc':<9} | {'Pat Macro-F1':<12} | {'Vert Acc':<9} | {'Norm F1':<8} | {'Ope F1':<8} | {'Opo F1'}")
    print("-" * 92)
    for r in table_rows:
        print(
            f"{r['experiment']:<18} | {r['patient_acc_pct']:>6.2f}%  | {r['patient_macro_f1_pct']:>9.2f}%  | "
            f"{r['vertebra_acc_pct']:>6.2f}%  | {r['normal_f1']:>6.2f}% | {r['osteopenia_f1']:>6.2f}% | {r['osteoporosis_f1']:>6.2f}%"
        )
    print("=" * 92)
    print(f"Saved FCoTNet ablation table to: {table_csv}")


if __name__ == "__main__":
    main()
