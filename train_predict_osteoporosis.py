#!/usr/bin/env python3
"""
Stage 4 of LUMOS Pipeline:
Per-Vertebra Clean Training (Avoiding Cement & Implants) and Per-Patient
Osteoporosis / Osteopenia / Normal Classification & Prediction.

Workflow:
  1. Parses `lumos_clinical_data.xlsx` (zero external dependencies — pure Python XML/ZIP)
     to obtain patient-level ground truth:
       - `0`: Normal       (T-score >= -1.0)
       - `1`: Osteopenia   (-2.5 < T-score < -1.0)
       - `2`: Osteoporosis (T-score <= -2.5)
  2. Filters per-vertebra GrabCut-segmented images using `skip == 0` from `implant_screen_v6.py`,
     ensuring vertebrae with metallic implants (screws, rods, cages) or bone cement (vertebroplasty)
     are strictly excluded from training and inference.
  3. Performs a strict Patient-Stratified Train (70%) / Val (15%) / Test (15%) split (no patient
     appears in more than one split).
  4. Trains a Dual-View (AP + LAT GrabCut vertebra crop + Level L1..L4 embedding) Deep Learning
     classifier + auxiliary T-score regressor on clean individual vertebrae.
  5. Aggregates predictions across each patient's clean vertebrae (`L1`..`L4` where `skip == 0`)
     to produce the final Per-Patient Diagnosis (`Normal`, `Osteopenia`, `Osteoporosis`).
"""

import argparse
import csv
import json
import math
import random
import re
import sys
import time
import xml.etree.ElementTree as ET
import zipfile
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


CLASS_NAMES = {0: "Normal", 1: "Osteopenia", 2: "Osteoporosis"}
LEVEL_TO_IDX = {"L1": 0, "L2": 1, "L3": 2, "L4": 3}


def seed_everything(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _excel_col_to_index(col_letters: str) -> int:
    idx = 0
    for ch in col_letters:
        if "A" <= ch <= "Z":
            idx = idx * 26 + (ord(ch) - ord("A") + 1)
    return idx - 1


def parse_lumos_clinical_xlsx(xlsx_path: Path) -> Dict[str, Dict[str, Any]]:
    """Zero-dependency parser for `lumos_clinical_data.xlsx` using Python standard library `zipfile` + `xml`."""
    if not xlsx_path.is_file():
        raise FileNotFoundError(f"Clinical spreadsheet not found: {xlsx_path}")

    ns = {"main": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
    with zipfile.ZipFile(str(xlsx_path), "r") as zf:
        shared_strings: List[str] = []
        if "xl/sharedStrings.xml" in zf.namelist():
            sst_root = ET.fromstring(zf.read("xl/sharedStrings.xml"))
            for si in sst_root.findall("main:si", ns):
                texts = [t.text or "" for t in si.findall(".//main:t", ns)]
                shared_strings.append("".join(texts))

        sheet_root = ET.fromstring(zf.read("xl/worksheets/sheet1.xml"))
        rows_data: List[Dict[int, str]] = []
        for row_el in sheet_root.findall(".//main:sheetData/main:row", ns):
            row_dict: Dict[int, str] = {}
            for c_el in row_el.findall("main:c", ns):
                ref = c_el.attrib.get("r", "")
                col_letters = re.sub(r"[0-9]", "", ref)
                col_idx = _excel_col_to_index(col_letters)
                c_type = c_el.attrib.get("t", "")
                v_el = c_el.find("main:v", ns)
                if v_el is None or v_el.text is None:
                    continue
                raw_val = v_el.text
                if c_type == "s":
                    s_idx = int(raw_val)
                    val_str = shared_strings[s_idx] if 0 <= s_idx < len(shared_strings) else raw_val
                else:
                    val_str = raw_val
                row_dict[col_idx] = val_str.strip()
            if row_dict:
                rows_data.append(row_dict)

    if not rows_data:
        raise RuntimeError(f"No rows found in {xlsx_path}")

    header_map = rows_data[0]
    col_by_name = {name: idx for idx, name in header_map.items()}

    patients_clinical: Dict[str, Dict[str, Any]] = {}
    for r in rows_data[1:]:
        raw_pid = r.get(col_by_name.get("patient_id", 0), "")
        if not raw_pid:
            continue
        try:
            pid_num = int(float(raw_pid))
            pid_str = f"lumos_x_{pid_num:03d}"
        except ValueError:
            pid_str = raw_pid if raw_pid.startswith("lumos_") else f"lumos_x_{raw_pid}"

        def _get_float(col_name: str, default: float = float("nan")) -> float:
            c_idx = col_by_name.get(col_name, -1)
            v_s = r.get(c_idx, "")
            if v_s == "":
                return default
            try:
                return float(v_s)
            except ValueError:
                return default

        t_val = _get_float("t_value")
        bmd_val = _get_float("bmd")
        osteo_raw = _get_float("Osteoporosis", default=-1.0)
        if int(round(osteo_raw)) in (0, 1, 2):
            class_id = int(round(osteo_raw))
        elif not math.isnan(t_val):
            if t_val >= -1.0:
                class_id = 0
            elif t_val > -2.5:
                class_id = 1
            else:
                class_id = 2
        else:
            continue

        # Estimate per-level T-score target from adjacent pair T-scores when available
        t_l12 = _get_float("T_L1-L2", t_val)
        t_l23 = _get_float("T_L2-L3", t_val)
        t_l34 = _get_float("T_L3-L4", t_val)
        level_t = {
            "L1": t_l12 if not math.isnan(t_l12) else t_val,
            "L2": 0.5 * (t_l12 + t_l23) if not (math.isnan(t_l12) or math.isnan(t_l23)) else t_val,
            "L3": 0.5 * (t_l23 + t_l34) if not (math.isnan(t_l23) or math.isnan(t_l34)) else t_val,
            "L4": t_l34 if not math.isnan(t_l34) else t_val,
        }

        patients_clinical[pid_str] = {
            "patient_id": pid_str,
            "class_id": class_id,
            "label": CLASS_NAMES[class_id],
            "t_value": round(t_val, 4) if not math.isnan(t_val) else -1.5,
            "bmd": round(bmd_val, 4) if not math.isnan(bmd_val) else 0.85,
            "age": _get_float("age", 60.0),
            "bmi": _get_float("BMI", 24.0),
            "gender": r.get(col_by_name.get("gender", -1), "Unknown"),
            "level_t": level_t,
        }

    return patients_clinical


def find_clinical_xlsx(inferenced_root: Path, explicit_path: Optional[str] = None) -> Path:
    """Locate `lumos_clinical_data.xlsx` across standard server/local paths."""
    candidates = []
    if explicit_path:
        candidates.append(Path(explicit_path))
    candidates.extend(
        [
            inferenced_root.parent / "lumos_registered" / "lumos" / "lumos_clinical_data.xlsx",
            inferenced_root.parent / "lumos_registered" / "lumos_clinical_data.xlsx",
            inferenced_root.parent / "lumos" / "lumos" / "lumos_clinical_data.xlsx",
            inferenced_root.parent / "lumos" / "lumos_clinical_data.xlsx",
            REMOTE_BASE_DIR / "lumos_registered" / "lumos" / "lumos_clinical_data.xlsx",
            REMOTE_BASE_DIR / "lumos" / "lumos" / "lumos_clinical_data.xlsx",
        ]
    )
    for c in candidates:
        if c.is_file():
            return c.resolve()
    raise FileNotFoundError(
        "Could not find lumos_clinical_data.xlsx. Specify --clinical-xlsx /path/to/lumos_clinical_data.xlsx"
    )


class CleanVertebraDataset(Dataset):
    """Dataset of clean (`skip == 0`) GrabCut-segmented vertebrae pairing AP and LAT crops."""

    def __init__(
        self,
        items: List[Dict[str, Any]],
        img_size: int = 224,
        is_train: bool = False,
    ) -> None:
        self.items = items
        self.img_size = img_size
        self.is_train = is_train

    def __len__(self) -> int:
        return len(self.items)

    def _load_crop(self, path_str: str) -> np.ndarray:
        if path_str and Path(path_str).is_file():
            img = cv2.imread(path_str, cv2.IMREAD_GRAYSCALE)
            if img is not None:
                if img.shape != (self.img_size, self.img_size):
                    img = cv2.resize(img, (self.img_size, self.img_size), interpolation=cv2.INTER_AREA)
                return img
        return np.zeros((self.img_size, self.img_size), dtype=np.uint8)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        it = self.items[idx]
        ap_raw = self._load_crop(it.get("ap_crop_path", ""))
        ap_msk = self._load_crop(it.get("ap_crop_masked_path", ""))
        lat_raw = self._load_crop(it.get("lat_crop_path", ""))
        lat_msk = self._load_crop(it.get("lat_crop_masked_path", ""))

        # If one view crop is missing, mirror from the available view
        if np.max(ap_raw) == 0 and np.max(lat_raw) > 0:
            ap_raw, ap_msk = lat_raw.copy(), lat_msk.copy()
        elif np.max(lat_raw) == 0 and np.max(ap_raw) > 0:
            lat_raw, lat_msk = ap_raw.copy(), ap_msk.copy()

        # Construct 3-channel dual-view representation:
        #   Ch 0: LAT GrabCut-masked vertebra (trabecular profile without surrounding tissue)
        #   Ch 1: AP  GrabCut-masked vertebra (coronal vertebral density)
        #   Ch 2: Average of LAT + AP unmasked ROI context (cortical endplate & bone-to-soft-tissue contrast)
        ch0 = lat_msk.astype(np.float32) / 255.0
        ch1 = ap_msk.astype(np.float32) / 255.0
        ch2 = 0.5 * (lat_raw.astype(np.float32) + ap_raw.astype(np.float32)) / 255.0
        stack = np.stack([ch0, ch1, ch2], axis=0)  # (3, H, W)

        if self.is_train:
            # Mild intensity & spatial augmentations preserving trabecular structure
            if random.random() < 0.5:
                # Slight random affine rotation (-8 to +8 deg) and scale (0.94 to 1.06)
                angle = random.uniform(-8.0, 8.0)
                scale = random.uniform(0.94, 1.06)
                tx = random.uniform(-0.04, 0.04) * self.img_size
                ty = random.uniform(-0.04, 0.04) * self.img_size
                M = cv2.getRotationMatrix2D((self.img_size * 0.5, self.img_size * 0.5), angle, scale)
                M[0, 2] += tx
                M[1, 2] += ty
                for c in range(3):
                    stack[c] = cv2.warpAffine(
                        stack[c], M, (self.img_size, self.img_size), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101
                    )
            if random.random() < 0.5:
                gain = random.uniform(0.92, 1.08)
                bias = random.uniform(-0.04, 0.04)
                stack = np.clip(stack * gain + bias, 0.0, 1.0)

        # Normalize with ImageNet statistics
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


class VertebraOsteoporosisClassifier(nn.Module):
    """Per-Vertebra Dual-View (AP + LAT GrabCut) Classifier with Level Embedding & T-Score Head."""

    def __init__(self, arch: str = "efficientnet_b0", pretrained: bool = True, dropout: float = 0.3) -> None:
        super().__init__()
        self.arch = normalize_arch_name(arch)
        self.backbone = MultiScaleBackbone(arch=self.arch, pretrained=pretrained)
        c3_dim = self.backbone.out_channels[2]
        c4_dim = self.backbone.out_channels[3]
        feat_dim = c3_dim + c4_dim

        self.level_embed = nn.Embedding(4, 32)
        self.head = nn.Sequential(
            nn.Linear(feat_dim + 32, 256),
            nn.LayerNorm(256),
            nn.SiLU(inplace=True),
            nn.Dropout(p=dropout),
            nn.Linear(256, 128),
            nn.LayerNorm(128),
            nn.SiLU(inplace=True),
            nn.Dropout(p=dropout * 0.5),
        )
        self.cls_out = nn.Linear(128, 3)     # 0: Normal, 1: Osteopenia, 2: Osteoporosis
        self.t_out = nn.Linear(128, 1)       # Continuous T-score prediction

    def forward(self, x: torch.Tensor, level_idx: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        feats = self.backbone(x)
        p3 = F.adaptive_avg_pool2d(feats[2], 1).flatten(1)
        p4 = F.adaptive_avg_pool2d(feats[3], 1).flatten(1)
        lv = self.level_embed(level_idx)
        h = self.head(torch.cat([p3, p4, lv], dim=1))
        logits = self.cls_out(h)
        t_pred = self.t_out(h).squeeze(-1)
        return logits, t_pred


def compute_classification_metrics(y_true: List[int], y_pred: List[int]) -> Dict[str, Any]:
    """Compute overall accuracy, macro-F1, and per-class precision/recall/F1 + confusion matrix."""
    y_t = np.asarray(y_true, dtype=int)
    y_p = np.asarray(y_pred, dtype=int)
    n = max(len(y_t), 1)
    acc = float(np.sum(y_t == y_p)) / float(n)

    cm = np.zeros((3, 3), dtype=int)
    for t, p in zip(y_t, y_p):
        if 0 <= t < 3 and 0 <= p < 3:
            cm[t, p] += 1

    per_class: Dict[str, Dict[str, float]] = {}
    f1s: List[float] = []
    for c_id, c_name in CLASS_NAMES.items():
        tp = int(cm[c_id, c_id])
        fp = int(cm[:, c_id].sum() - tp)
        fn = int(cm[c_id, :].sum() - tp)
        tn = int(cm.sum() - tp - fp - fn)
        prec = float(tp) / float(max(tp + fp, 1))
        rec = float(tp) / float(max(tp + fn, 1))
        spec = float(tn) / float(max(tn + fp, 1))
        f1 = 2.0 * prec * rec / max(prec + rec, 1e-8)
        f1s.append(f1)
        per_class[c_name] = {
            "precision": round(prec * 100.0, 2),
            "recall_sensitivity": round(rec * 100.0, 2),
            "specificity": round(spec * 100.0, 2),
            "f1": round(f1 * 100.0, 2),
            "support": int(cm[c_id, :].sum()),
        }

    return {
        "num_samples": len(y_t),
        "accuracy_pct": round(acc * 100.0, 2),
        "macro_f1_pct": round(float(np.mean(f1s)) * 100.0, 2),
        "per_class": per_class,
        "confusion_matrix": cm.tolist(),
    }


@torch.no_grad()
def evaluate_vertebra_and_patient_level(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    skipped_by_patient: Dict[str, List[str]],
) -> Tuple[Dict[str, Any], List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Evaluate per-vertebra predictions on clean vertebrae and aggregate into per-patient diagnoses."""
    model.eval()
    vert_rows: List[Dict[str, Any]] = []
    patient_buckets: Dict[str, List[Dict[str, Any]]] = {}

    for batch in loader:
        imgs = batch["image"].to(device)
        lvl_idx = batch["level_idx"].to(device)
        labels = batch["label"].numpy()
        t_vals = batch["t_value"].numpy()
        pids = batch["patient_id"]
        lvls = batch["level"]

        logits, t_preds = model(imgs, lvl_idx)
        probs = F.softmax(logits, dim=-1).cpu().numpy()
        t_preds_np = t_preds.cpu().numpy()

        for i in range(len(pids)):
            pid = pids[i]
            lvl = lvls[i]
            gt_c = int(labels[i])
            pr_c = int(np.argmax(probs[i]))
            row = {
                "patient_id": pid,
                "level": lvl,
                "gt_class_id": gt_c,
                "gt_label": CLASS_NAMES[gt_c],
                "pred_class_id": pr_c,
                "pred_label": CLASS_NAMES[pr_c],
                "prob_normal": round(float(probs[i, 0]), 4),
                "prob_osteopenia": round(float(probs[i, 1]), 4),
                "prob_osteoporosis": round(float(probs[i, 2]), 4),
                "gt_t_score": round(float(t_vals[i]), 3),
                "pred_t_score": round(float(t_preds_np[i]), 3),
            }
            vert_rows.append(row)
            patient_buckets.setdefault(pid, []).append(row)

    v_true = [r["gt_class_id"] for r in vert_rows]
    v_pred = [r["pred_class_id"] for r in vert_rows]
    vert_metrics = compute_classification_metrics(v_true, v_pred)

    patient_rows: List[Dict[str, Any]] = []
    for pid, v_list in sorted(patient_buckets.items()):
        v_list_sorted = sorted(v_list, key=lambda x: x["level"])
        gt_c = v_list_sorted[0]["gt_class_id"]
        gt_t = v_list_sorted[0]["gt_t_score"]

        # Aggregate probabilities across ONLY the clean (non-skipped) vertebrae of this patient
        p_norm = float(np.mean([v["prob_normal"] for v in v_list_sorted]))
        p_ope = float(np.mean([v["prob_osteopenia"] for v in v_list_sorted]))
        p_opo = float(np.mean([v["prob_osteoporosis"] for v in v_list_sorted]))
        mean_probs = np.array([p_norm, p_ope, p_opo], dtype=np.float32)
        pred_c = int(np.argmax(mean_probs))
        pred_t_mean = float(np.mean([v["pred_t_score"] for v in v_list_sorted]))
        pred_t_min = float(np.min([v["pred_t_score"] for v in v_list_sorted]))

        clean_lvls = [v["level"] for v in v_list_sorted]
        skip_lvls = sorted(skipped_by_patient.get(pid, []))

        patient_rows.append(
            {
                "patient_id": pid,
                "gt_class_id": gt_c,
                "gt_label": CLASS_NAMES[gt_c],
                "pred_class_id": pred_c,
                "pred_label": CLASS_NAMES[pred_c],
                "correct": int(gt_c == pred_c),
                "prob_normal": round(p_norm, 4),
                "prob_osteopenia": round(p_ope, 4),
                "prob_osteoporosis": round(p_opo, 4),
                "gt_t_score": round(gt_t, 3),
                "pred_t_score_mean": round(pred_t_mean, 3),
                "pred_t_score_lowest": round(pred_t_min, 3),
                "n_clean_vertebrae_used": len(clean_lvls),
                "clean_levels_used": ",".join(clean_lvls),
                "n_skipped_vertebrae": len(skip_lvls),
                "skipped_levels_avoided": ",".join(skip_lvls),
            }
        )

    p_true = [r["gt_class_id"] for r in patient_rows]
    p_pred = [r["pred_class_id"] for r in patient_rows]
    patient_metrics = compute_classification_metrics(p_true, p_pred)

    return (
        {
            "patient_level": patient_metrics,
            "vertebra_level": vert_metrics,
        },
        patient_rows,
        vert_rows,
    )


def build_clean_vertebra_items(
    inferenced_root: Path,
    clinical_map: Dict[str, Dict[str, Any]],
) -> Tuple[List[Dict[str, Any]], Dict[str, List[str]]]:
    """Match clean GrabCut crops (`skip == 0`) with patient clinical labels (`Normal/Osteopenia/Osteoporosis`)."""
    gc_all_csv = inferenced_root / "grabcut_all_vertebrae_dataset.csv"
    if not gc_all_csv.is_file():
        raise FileNotFoundError(
            f"Missing {gc_all_csv}. Run Stage 3 (`grabcut_lumos_segmentation.py`) first."
        )

    ap_by_key: Dict[Tuple[str, str], Dict[str, str]] = {}
    lat_by_key: Dict[Tuple[str, str], Dict[str, str]] = {}
    skipped_by_patient: Dict[str, List[str]] = {}

    with open(gc_all_csv, "r", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            pid = r["patient_id"]
            lvl = r["level"]
            sk = int(r.get("skip", 0) or 0)
            if sk == 1:
                if lvl not in skipped_by_patient.setdefault(pid, []):
                    skipped_by_patient[pid].append(lvl)
                continue
            if r["view"].upper() == "AP":
                ap_by_key[(pid, lvl)] = r
            else:
                lat_by_key[(pid, lvl)] = r

    clean_keys = sorted(set(ap_by_key.keys()) | set(lat_by_key.keys()))
    items: List[Dict[str, Any]] = []

    for pid, lvl in clean_keys:
        if lvl in skipped_by_patient.get(pid, []):
            continue
        clin = clinical_map.get(pid)
        if clin is None:
            continue
        ra = ap_by_key.get((pid, lvl), {})
        rl = lat_by_key.get((pid, lvl), {})
        lvl_t = clin["level_t"].get(lvl, clin["t_value"])

        items.append(
            {
                "patient_id": pid,
                "level": lvl,
                "level_idx": LEVEL_TO_IDX.get(lvl, 0),
                "class_id": int(clin["class_id"]),
                "label": clin["label"],
                "t_value": float(lvl_t),
                "ap_crop_path": ra.get("crop_path", ""),
                "ap_crop_masked_path": ra.get("crop_masked_path", ""),
                "lat_crop_path": rl.get("crop_path", ""),
                "lat_crop_masked_path": rl.get("crop_masked_path", ""),
            }
        )

    return items, skipped_by_patient


def split_patients_stratified(
    items: List[Dict[str, Any]],
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 42,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Stratified patient-level split so all clean vertebrae of a patient stay in the same split."""
    patients_by_class: Dict[int, List[str]] = {0: [], 1: [], 2: []}
    seen_pids = set()
    for it in items:
        pid = it["patient_id"]
        if pid not in seen_pids:
            seen_pids.add(pid)
            patients_by_class[it["class_id"]].append(pid)

    rng = random.Random(seed)
    train_pids, val_pids, test_pids = set(), set(), set()
    for c_id, pid_list in patients_by_class.items():
        pid_list = sorted(pid_list)
        rng.shuffle(pid_list)
        n = len(pid_list)
        n_test = max(1, int(round(n * test_ratio))) if n >= 3 else 0
        n_val = max(1, int(round(n * val_ratio))) if n >= 3 else 0
        test_pids.update(pid_list[:n_test])
        val_pids.update(pid_list[n_test : n_test + n_val])
        train_pids.update(pid_list[n_test + n_val :])

    train_items = [it for it in items if it["patient_id"] in train_pids]
    val_items = [it for it in items if it["patient_id"] in val_pids]
    test_items = [it for it in items if it["patient_id"] in test_pids]
    return train_items, val_items, test_items


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train & Predict Osteoporosis / Osteopenia / Normal on Clean Per-Vertebra GrabCut Images."
    )
    parser.add_argument(
        "--inferenced-root",
        type=str,
        default=str(REMOTE_BASE_DIR / "Inferenced_LUMOS"),
        help="Path to Inferenced_LUMOS folder.",
    )
    parser.add_argument(
        "--clinical-xlsx",
        type=str,
        default=None,
        help="Optional explicit path to lumos_clinical_data.xlsx.",
    )
    parser.add_argument(
        "--arch",
        type=str,
        default="efficientnet_b0",
        help="Backbone architecture for vertebra classifier (default: efficientnet_b0).",
    )
    parser.add_argument("--epochs", type=int, default=60, help="Training epochs (default: 60).")
    parser.add_argument("--batch-size", type=int, default=32, help="Batch size (default: 32).")
    parser.add_argument("--img-size", type=int, default=224, help="Input crop size (default: 224).")
    parser.add_argument("--lr", type=float, default=3e-4, help="Learning rate (default: 3e-4).")
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default=None)
    args = parser.parse_args()

    seed_everything(args.seed)
    inf_root = Path(args.inferenced_root).resolve()
    out_dir = inf_root / "osteoporosis_classifier"
    out_dir.mkdir(parents=True, exist_ok=True)

    xlsx_path = find_clinical_xlsx(inf_root, args.clinical_xlsx)
    clinical_map = parse_lumos_clinical_xlsx(xlsx_path)

    # Save parsed clinical labels CSV
    clinical_csv = inf_root / "lumos_clinical_labels.csv"
    with open(clinical_csv, "w", encoding="utf-8", newline="") as f:
        cols = ["patient_id", "class_id", "label", "t_value", "bmd", "age", "bmi", "gender"]
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for _, v in sorted(clinical_map.items()):
            w.writerow(v)

    items, skipped_by_patient = build_clean_vertebra_items(inf_root, clinical_map)
    if not items:
        raise RuntimeError("No clean vertebra items matched with clinical labels.")

    train_items, val_items, test_items = split_patients_stratified(items, seed=args.seed)

    device = torch.device(
        args.device if args.device else ("cuda" if torch.cuda.is_available() else "cpu")
    )

    print("=" * 88)
    print("STAGE 4: PER-VERTEBRA CLEAN TRAINING & PER-PATIENT OSTEOPOROSIS PREDICTION")
    print(f"  Clinical Data File   : {xlsx_path} ({len(clinical_map)} labeled patients)")
    print(f"  Clean Vertebrae Used : {len(items)} (Train={len(train_items)}, Val={len(val_items)}, Test={len(test_items)})")
    print(f"  Patients w/ Skipped  : {len(skipped_by_patient)} patients had >=1 cement/implant vertebra excluded")
    print(f"  Backbone Arch        : {args.arch} (Dual-View AP+LAT GrabCut + Level Embedding)")
    print(f"  Epochs               : {args.epochs} | Batch Size: {args.batch_size} | Device: {device}")
    print("=" * 88)

    train_ds = CleanVertebraDataset(train_items, img_size=args.img_size, is_train=True)
    val_ds = CleanVertebraDataset(val_items, img_size=args.img_size, is_train=False)
    test_ds = CleanVertebraDataset(test_items, img_size=args.img_size, is_train=False)
    all_ds = CleanVertebraDataset(items, img_size=args.img_size, is_train=False)

    nw = 0 if sys.platform.startswith("win") else args.num_workers
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=nw, pin_memory=(device.type == "cuda"))
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=nw)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False, num_workers=nw)
    all_loader = DataLoader(all_ds, batch_size=args.batch_size, shuffle=False, num_workers=nw)

    # Compute inverse class frequency weights on training split to handle class imbalance
    cls_counts = np.bincount([it["class_id"] for it in train_items], minlength=3).astype(np.float32)
    cls_weights = float(cls_counts.sum()) / (3.0 * np.maximum(cls_counts, 1.0))
    cls_weights_t = torch.tensor(cls_weights, dtype=torch.float32, device=device)

    model = VertebraOsteoporosisClassifier(arch=args.arch, pretrained=True).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, args.epochs), eta_min=args.lr * 0.02)

    best_val_score = -1.0
    best_ckpt_path = out_dir / "best_osteoporosis_model.pt"
    history: List[Dict[str, Any]] = []

    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        model.train()
        running_loss = 0.0
        n_batches = 0

        for batch in train_loader:
            imgs = batch["image"].to(device)
            lvl_idx = batch["level_idx"].to(device)
            labels = batch["label"].to(device)
            t_targets = batch["t_value"].to(device)

            optimizer.zero_grad()
            logits, t_preds = model(imgs, lvl_idx)
            loss_cls = F.cross_entropy(logits, labels, weight=cls_weights_t)
            loss_t = F.smooth_l1_loss(t_preds, t_targets)
            loss = loss_cls + 0.15 * loss_t
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()

            running_loss += float(loss.item())
            n_batches += 1

        scheduler.step()
        train_loss = running_loss / max(n_batches, 1)
        val_eval, _, _ = evaluate_vertebra_and_patient_level(model, val_loader, device, skipped_by_patient)
        elapsed = time.time() - t0

        pat_acc = val_eval["patient_level"]["accuracy_pct"]
        pat_f1 = val_eval["patient_level"]["macro_f1_pct"]
        vert_acc = val_eval["vertebra_level"]["accuracy_pct"]
        score = 0.6 * pat_f1 + 0.4 * pat_acc

        is_best = score >= best_val_score
        if is_best:
            best_val_score = score
            torch.save(
                {
                    "epoch": epoch,
                    "arch": args.arch,
                    "model_state_dict": model.state_dict(),
                    "val_patient_accuracy_pct": pat_acc,
                    "val_patient_macro_f1_pct": pat_f1,
                },
                best_ckpt_path,
            )

        rec = {
            "epoch": epoch,
            "elapsed_sec": round(elapsed, 2),
            "train_loss": round(train_loss, 4),
            "val_vertebra_acc_pct": vert_acc,
            "val_patient_acc_pct": pat_acc,
            "val_patient_macro_f1_pct": pat_f1,
        }
        history.append(rec)
        star = " [BEST]" if is_best else ""
        if epoch == 1 or epoch % 5 == 0 or is_best or epoch == args.epochs:
            print(
                f"Epoch [{epoch:03d}/{args.epochs:03d}] train_loss={train_loss:.4f} | "
                f"Val Vertebra Acc={vert_acc:.2f}% | Val Patient Acc={pat_acc:.2f}% | "
                f"Val Patient Macro-F1={pat_f1:.2f}% | {elapsed:.1f}s{star}",
                flush=True,
            )

    with open(out_dir / "training_log.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(history[0].keys()))
        w.writeheader()
        w.writerows(history)

    # Load best model for final held-out Test Evaluation and Full-Cohort Per-Patient Prediction
    try:
        best_ckpt = torch.load(best_ckpt_path, map_location=device, weights_only=False)
    except TypeError:
        best_ckpt = torch.load(best_ckpt_path, map_location=device)
    model.load_state_dict(best_ckpt["model_state_dict"])

    test_metrics, test_patient_rows, test_vert_rows = evaluate_vertebra_and_patient_level(
        model, test_loader, device, skipped_by_patient
    )
    full_metrics, all_patient_rows, all_vert_rows = evaluate_vertebra_and_patient_level(
        model, all_loader, device, skipped_by_patient
    )

    # Mark split membership ('train', 'val', 'test') on full-cohort predictions
    test_pid_set = {it["patient_id"] for it in test_items}
    val_pid_set = {it["patient_id"] for it in val_items}
    for r in all_patient_rows:
        pid = r["patient_id"]
        r["split"] = "test" if pid in test_pid_set else ("val" if pid in val_pid_set else "train")
    for r in all_vert_rows:
        pid = r["patient_id"]
        r["split"] = "test" if pid in test_pid_set else ("val" if pid in val_pid_set else "train")

    pat_csv = out_dir / "per_patient_predictions.csv"
    vert_csv = out_dir / "per_vertebra_predictions.csv"
    test_pat_csv = out_dir / "test_per_patient_predictions.csv"

    for path, rows in (
        (pat_csv, all_patient_rows),
        (vert_csv, all_vert_rows),
        (test_pat_csv, test_patient_rows),
    ):
        if rows:
            with open(path, "w", encoding="utf-8", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
                w.writeheader()
                w.writerows(rows)

    report_json = out_dir / "evaluation_report.json"
    with open(report_json, "w", encoding="utf-8") as f:
        json.dump(
            {
                "arch": args.arch,
                "best_epoch": int(best_ckpt["epoch"]),
                "checkpoint": str(best_ckpt_path),
                "held_out_test_metrics": test_metrics,
                "full_cohort_metrics": full_metrics,
            },
            f,
            indent=2,
        )

    print("=" * 88)
    print(
        f"STAGE 4 COMPLETE! Held-Out Test Set Per-Patient Accuracy: "
        f"{test_metrics['patient_level']['accuracy_pct']:.2f}% | "
        f"Macro-F1: {test_metrics['patient_level']['macro_F1_pct' if 'macro_F1_pct' in test_metrics['patient_level'] else 'macro_f1_pct']:.2f}%"
    )
    print(f"  Per-Patient Predictions CSV  : {pat_csv}")
    print(f"  Per-Vertebra Predictions CSV : {vert_csv}")
    print(f"  Evaluation Report JSON       : {report_json}")
    print("=" * 88)


if __name__ == "__main__":
    main()
