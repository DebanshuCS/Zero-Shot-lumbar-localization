"""
Training Pipeline for Lumbar Spine Landmark Localization (Backbone + FPN + DSNT).

Supports:
  - Backbones: `efficientnet_b0`, `convnext_tiny` (`convxnet_tiny`), `efficientnet_v2_s`,
    `swin_t`, `densenet121`, `regnet_y_400mf`, `hrnet_w18`, `resnet50`, `vgg16`
  - Views: `ap`, `la` (or `lat`), or `both` (trains both AP and LA localizers sequentially)
  - Saves checkpoints to: `runs/dataset2024_<view>_<arch>_fpn_dsnt/best.pt`
"""

import argparse
import csv
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader

try:
    from tqdm import tqdm
except ImportError:
    tqdm = None

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from configs.default_config import (
    DEFAULT_DATASET_ROOT,
    DEFAULT_RUNS_DIR,
    DEFAULT_SPLITS_DIR,
    SUPPORTED_ARCHITECTURES,
)
from data.dataset2024 import build_dataloaders
from data.preprocessing import PREPROCESS_MODES, RadiographPreprocessor
from models.backbones import ALL_PROPOSED_MODELS, normalize_arch_name
from models.localizer import LumbarDSNTLocalizer
from utils.losses import DSNTLandmarkLoss
from utils.metrics import LandmarkEvaluator


def seed_everything(seed: int = 42) -> None:
    import random

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def train_one_epoch(
    model: LumbarDSNTLocalizer,
    loader: DataLoader,
    criterion: DSNTLandmarkLoss,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    epoch: int = 1,
    total_epochs: int = 1,
    scaler: Optional[Any] = None,
    grad_clip: float = 5.0,
) -> Dict[str, float]:
    model.train()
    use_amp = scaler is not None and device.type == "cuda"

    running_loss = 0.0
    running_euc = 0.0
    running_reg = 0.0
    running_mre = 0.0
    n_samples = 0

    total_batches = len(loader)
    iterator = (
        tqdm(
            loader,
            total=total_batches,
            desc=f"Epoch [{epoch:03d}/{total_epochs:03d}] Train",
            leave=False,
            dynamic_ncols=True,
        )
        if tqdm is not None
        else loader
    )

    for step, batch in enumerate(iterator, start=1):
        images = batch["image"].to(device, non_blocking=True)
        target_norm = batch["target_norm"].to(device, non_blocking=True)
        bsz = images.size(0)

        optimizer.zero_grad(set_to_none=True)

        if use_amp:
            with torch.cuda.amp.autocast():
                outputs = model(images)
                losses = criterion(
                    outputs["coords_norm"], outputs["heatmaps"], target_norm
                )
                loss = losses["loss"]
            scaler.scale(loss).backward()
            if grad_clip > 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            scaler.step(optimizer)
            scaler.update()
        else:
            outputs = model(images)
            losses = criterion(
                outputs["coords_norm"], outputs["heatmaps"], target_norm
            )
            loss = losses["loss"]
            loss.backward()
            if grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step()

        running_loss += float(loss.item()) * bsz
        running_euc += float(losses["loss_euc"].item()) * bsz
        running_reg += float(losses["loss_reg"].item()) * bsz
        running_mre += float(losses["val_mre"].item()) * bsz
        n_samples += bsz

        if tqdm is not None:
            iterator.set_postfix(
                loss=f"{running_loss / n_samples:.4f}",
                mre=f"{running_mre / n_samples:.4f}",
            )
        elif step == 1 or step % 10 == 0 or step == total_batches:
            print(
                f"  [Train] Epoch {epoch:03d} | Batch {step:03d}/{total_batches:03d} | "
                f"loss={running_loss / n_samples:.4f} | mre={running_mre / n_samples:.4f}",
                flush=True,
            )

    denom = max(n_samples, 1)
    return {
        "train_loss": running_loss / denom,
        "train_loss_euc": running_euc / denom,
        "train_loss_reg": running_reg / denom,
        "train_mre": running_mre / denom,
    }


@torch.no_grad()
def evaluate_loader(
    model: LumbarDSNTLocalizer,
    loader: DataLoader,
    criterion: DSNTLandmarkLoss,
    device: torch.device,
    input_size: Tuple[int, int] = (512, 512),
    desc: str = "Val",
) -> Dict[str, Any]:
    model.eval()
    evaluator = LandmarkEvaluator(input_size=input_size)

    running_loss = 0.0
    running_euc = 0.0
    running_reg = 0.0
    n_samples = 0

    total_batches = len(loader)
    iterator = (
        tqdm(
            loader,
            total=total_batches,
            desc=f"  [{desc}]",
            leave=False,
            dynamic_ncols=True,
        )
        if tqdm is not None
        else loader
    )

    for batch in iterator:
        images = batch["image"].to(device, non_blocking=True)
        target_norm = batch["target_norm"].to(device, non_blocking=True)
        orig_sizes = batch["orig_size"]
        bsz = images.size(0)

        outputs = model(images)
        losses = criterion(
            outputs["coords_norm"], outputs["heatmaps"], target_norm
        )

        running_loss += float(losses["loss"].item()) * bsz
        running_euc += float(losses["loss_euc"].item()) * bsz
        running_reg += float(losses["loss_reg"].item()) * bsz
        n_samples += bsz

        evaluator.update(
            pred_norm=outputs["coords_norm"],
            target_norm=target_norm,
            orig_sizes=orig_sizes,
        )

    denom = max(n_samples, 1)
    summary = evaluator.summarize()
    summary["loss"] = running_loss / denom
    summary["loss_euc"] = running_euc / denom
    summary["loss_reg"] = running_reg / denom
    return summary


def train_single_view(
    args: argparse.Namespace,
    view: str,
    arch_override: Optional[str] = None,
) -> Dict[str, Any]:
    view_key = "la" if view.strip().lower() in ("la", "lat") else "ap"
    arch_norm = normalize_arch_name(arch_override or args.arch)
    image_size = (args.img_size, args.img_size)

    run_name = args.run_name or f"dataset2024_{view_key}_{arch_norm}_fpn_dsnt"
    run_dir = Path(args.output_root) / run_name
    run_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device(
        args.device
        if args.device
        else ("cuda" if torch.cuda.is_available() else "cpu")
    )

    preprocessor = RadiographPreprocessor(
        mode=args.preprocess,
        p_low=args.p_low,
        p_high=args.p_high,
        clahe_clip_limit=args.clahe_clip,
        clahe_tile_size=args.clahe_tile,
        gamma=args.gamma,
    )

    # On Windows + CPU, multiprocessing worker spawn overhead and CPU thread contention
    # can stall the first batch; default to 0 workers on Windows CPU unless explicitly set.
    effective_workers = args.num_workers
    if effective_workers is None:
        effective_workers = 0 if (os.name == "nt" and device.type == "cpu") else 2

    print("=" * 80)
    print(f"Training Lumbar Spine DSNT Localizer")
    print(f"  View           : {view_key.upper()}")
    print(f"  Backbone Arch  : {arch_norm} + FPN ({args.fpn_channels}ch) + DSNT")
    print(f"  Preprocessing  : {args.preprocess} (CLAHE clip={args.clahe_clip}, tile={args.clahe_tile}x{args.clahe_tile}, clip=[{args.p_low}%, {args.p_high}%])")
    print(f"  Input Size     : {image_size[0]}x{image_size[1]} | Batch Size: {args.batch_size} | Workers: {effective_workers}")
    print(f"  Device         : {device}")
    print(f"  Run Directory  : {run_dir}")
    if device.type == "cpu":
        print(
            "  [NOTE] Running on CPU (torch.cuda.is_available() == False). "
            "If you have an NVIDIA GPU, install CUDA PyTorch in .venv for 25x faster training."
        )
    print("=" * 80, flush=True)

    train_loader, val_loader, test_loader, splits = build_dataloaders(
        dataset_root=args.dataset_root,
        view=view_key,
        image_size=image_size,
        batch_size=args.batch_size,
        val_ratio=args.val_ratio,
        test_ratio=args.test_ratio,
        num_workers=effective_workers,
        seed=args.seed,
        splits_dir=args.splits_dir,
        max_samples=args.max_samples,
        preprocessor=preprocessor,
    )
    print(
        f"Dataset splits ({view_key.upper()}): "
        f"Train={len(splits['train'])} ({len(train_loader)} batches), "
        f"Val={len(splits['val'])} ({len(val_loader)} batches), "
        f"Test={len(splits['test'])} ({len(test_loader)} batches)",
        flush=True,
    )

    print(f"Initializing {arch_norm} + FPN + DSNT model...", flush=True)
    model = LumbarDSNTLocalizer(
        arch=arch_norm,
        fpn_channels=args.fpn_channels,
        head_channels=args.head_channels,
        pretrained=not (args.no_pretrained or getattr(args, "pretrained_ckpt", None)),
    ).to(device)
    if getattr(args, "pretrained_ckpt", None) and Path(args.pretrained_ckpt).is_file():
        try:
            init_ckpt = torch.load(args.pretrained_ckpt, map_location=device, weights_only=False)
        except TypeError:
            init_ckpt = torch.load(args.pretrained_ckpt, map_location=device)
        state = init_ckpt.get("model_state_dict", init_ckpt)
        model.load_state_dict(state, strict=False)
        print(f"  [INIT] Loaded pretrained localizer weights from: {args.pretrained_ckpt}", flush=True)
    print("Model initialized! Starting Epoch 1...", flush=True)

    criterion = DSNTLandmarkLoss(
        reg_type=args.reg_type,
        reg_weight=args.reg_weight,
        sigma_t=args.sigma_t,
        wing_weight=args.wing_weight,
    )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay,
    )

    # Linear warmup + Cosine Annealing LR schedule
    warmup_epochs = max(0, min(args.warmup_epochs, args.epochs - 1))
    if warmup_epochs > 0:
        warmup_sched = torch.optim.lr_scheduler.LinearLR(
            optimizer, start_factor=0.1, end_factor=1.0, total_iters=warmup_epochs
        )
        cosine_sched = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=max(1, args.epochs - warmup_epochs), eta_min=args.lr * 0.01
        )
        scheduler = torch.optim.lr_scheduler.SequentialLR(
            optimizer, schedulers=[warmup_sched, cosine_sched], milestones=[warmup_epochs]
        )
    else:
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=max(1, args.epochs), eta_min=args.lr * 0.01
        )

    scaler = torch.cuda.amp.GradScaler() if (device.type == "cuda" and args.amp) else None

    best_val_mre = float("inf")
    epochs_no_improve = 0
    history = []
    start_epoch = 1
    csv_log_path = run_dir / "training_log.csv"

    # Resume from existing last.pt if --resume is set
    last_ckpt_path = run_dir / "last.pt"
    best_ckpt_path = run_dir / "best.pt"
    if getattr(args, "resume", False) and last_ckpt_path.is_file():
        try:
            try:
                last_ckpt = torch.load(last_ckpt_path, map_location=device, weights_only=False)
            except TypeError:
                last_ckpt = torch.load(last_ckpt_path, map_location=device)
            model.load_state_dict(last_ckpt["model_state_dict"])
            if "optimizer_state_dict" in last_ckpt:
                optimizer.load_state_dict(last_ckpt["optimizer_state_dict"])
            start_epoch = int(last_ckpt.get("epoch", 0)) + 1
            for _ in range(start_epoch - 1):
                scheduler.step()
            if best_ckpt_path.is_file():
                try:
                    b_ckpt = torch.load(best_ckpt_path, map_location="cpu", weights_only=False)
                except TypeError:
                    b_ckpt = torch.load(best_ckpt_path, map_location="cpu")
                best_val_mre = float(b_ckpt.get("val_mre", best_val_mre))
            if (run_dir / "history.json").is_file():
                with open(run_dir / "history.json", "r", encoding="utf-8") as f:
                    history = json.load(f)
            print(
                f"  [RESUME] Loaded {last_ckpt_path} at epoch {start_epoch - 1} "
                f"(best_val_mre={best_val_mre:.6f}). Continuing to epoch {args.epochs}...",
                flush=True,
            )
        except Exception as exc:
            print(f"  [WARNING] Could not resume from {last_ckpt_path} ({exc}); starting from Epoch 1.")
            start_epoch = 1

    for epoch in range(start_epoch, args.epochs + 1):
        t0 = time.time()
        train_stats = train_one_epoch(
            model=model,
            loader=train_loader,
            criterion=criterion,
            optimizer=optimizer,
            device=device,
            epoch=epoch,
            total_epochs=args.epochs,
            scaler=scaler,
        )
        val_stats = evaluate_loader(
            model=model,
            loader=val_loader,
            criterion=criterion,
            device=device,
            input_size=image_size,
            desc=f"Epoch {epoch:03d} Val",
        )
        scheduler.step()
        elapsed = time.time() - t0

        val_mre = val_stats["val_mre"]
        val_px = val_stats["mre_orig_px"]
        sdr_2pct = val_stats["accuracy_sdr_normalized"]["SDR@2.0%"]
        pck_20px = val_stats["accuracy_pck_orig_px"]["PCK@20px"]

        is_best = val_mre < best_val_mre
        if is_best:
            best_val_mre = val_mre
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1

        ckpt_payload = {
            "epoch": epoch,
            "arch": arch_norm,
            "view": view_key,
            "image_size": list(image_size),
            "fpn_channels": args.fpn_channels,
            "head_channels": args.head_channels,
            "preprocess_config": preprocessor.to_config_dict(),
            "val_mre": val_mre,
            "mre_orig_px": val_px,
            "accuracy_sdr_2pct": sdr_2pct,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
        }
        torch.save(ckpt_payload, run_dir / "last.pt")
        if is_best:
            torch.save(ckpt_payload, run_dir / "best.pt")

        epoch_record = {
            "epoch": epoch,
            "lr": float(optimizer.param_groups[0]["lr"]),
            "elapsed_sec": round(elapsed, 2),
            **train_stats,
            "val_loss": val_stats["loss"],
            "val_mre": val_mre,
            "val_mre_orig_px": val_px,
            "val_sdr_2.0%": sdr_2pct,
            "val_pck_20px": pck_20px,
            "val_angle_mae_deg": val_stats["endplate_angle_mae_deg"],
        }
        history.append(epoch_record)

        with open(run_dir / "history.json", "w", encoding="utf-8") as f:
            json.dump(history, f, indent=2)

        with open(csv_log_path, "w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(history[0].keys()))
            writer.writeheader()
            writer.writerows(history)

        star = " [BEST]" if is_best else ""
        print(
            f"Epoch [{epoch:03d}/{args.epochs:03d}] "
            f"train_loss={train_stats['train_loss']:.4f} | "
            f"val_loss={val_stats['loss']:.4f} | "
            f"val_mre={val_mre:.5f} ({val_px:.2f}px) | "
            f"SDR@2%={sdr_2pct:.2f}% | PCK@20px={pck_20px:.2f}% | "
            f"{elapsed:.1f}s{star}"
        )

        if args.patience > 0 and epochs_no_improve >= args.patience:
            print(f"Early stopping triggered after {epoch} epochs (patience={args.patience}).")
            break

    # Load best checkpoint and evaluate on held-out Test split
    try:
        best_ckpt = torch.load(run_dir / "best.pt", map_location=device, weights_only=False)
    except TypeError:
        best_ckpt = torch.load(run_dir / "best.pt", map_location=device)
    model.load_state_dict(best_ckpt["model_state_dict"])
    test_report = evaluate_loader(
        model=model,
        loader=test_loader,
        criterion=criterion,
        device=device,
        input_size=image_size,
    )
    test_report["arch"] = arch_norm
    test_report["view"] = view_key
    test_report["best_epoch"] = int(best_ckpt["epoch"])
    test_report["checkpoint"] = str((run_dir / "best.pt").resolve())

    with open(run_dir / "test_metrics.json", "w", encoding="utf-8") as f:
        json.dump(test_report, f, indent=2)

    print("-" * 80)
    print(
        f"[{view_key.upper()} - {arch_norm}] Best Val MRE: {best_val_mre:.6f} | "
        f"Test MRE: {test_report['val_mre']:.6f} ({test_report['mre_orig_px']:.2f} px) | "
        f"Test SDR@2%: {test_report['accuracy_sdr_normalized']['SDR@2.0%']:.2f}% | "
        f"Saved to: {run_dir / 'best.pt'}"
    )
    print("-" * 80)
    return test_report


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train Deep CNN + FPN + DSNT Lumbar Spine Landmark Localizer (L1a-L4b)."
    )
    parser.add_argument(
        "--dataset-root",
        type=str,
        default=str(DEFAULT_DATASET_ROOT),
        help="Path to dataset2024 directory containing AP and LA folders (default: /nas_hcfc/debanshu001/Loc_LUMOS/dataset).",
    )
    parser.add_argument(
        "--view",
        type=str,
        default="la",
        choices=["ap", "la", "lat", "both"],
        help="Radiograph view to train: 'ap', 'la' ('lat'), or 'both'.",
    )
    parser.add_argument(
        "--arch",
        type=str,
        default="efficientnet_b0",
        help=(
            "Backbone architecture: efficientnet_b0, convnext_tiny (or convxnet_tiny), "
            "efficientnet_v2_s, swin_t, densenet121, regnet_y_400mf, hrnet_w18, "
            "convnextv2_tiny, resnet50, vgg16, or 'all' to run all proposed models sequentially."
        ),
    )
    parser.add_argument("--epochs", type=int, default=150, help="Total training epochs per model/view (default: 150).")
    parser.add_argument("--warmup-epochs", type=int, default=5)
    parser.add_argument("--patience", type=int, default=0, help="Early stopping patience (default: 0 = run all 150 epochs).")
    parser.add_argument("--resume", action="store_true", help="Resume from last.pt if present in run directory.")
    parser.add_argument("--pretrained-ckpt", type=str, default=None, help="Path to best.pt checkpoint to initialize weights for LUMOS fine-tuning.")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--img-size", type=int, default=512)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--fpn-channels", type=int, default=256)
    parser.add_argument("--head-channels", type=int, default=128)
    parser.add_argument(
        "--preprocess",
        type=str,
        default="clahe",
        choices=list(PREPROCESS_MODES),
        help="Radiographic preprocessing mode: clahe, multichannel, full, intensity, or none.",
    )
    parser.add_argument("--clahe-clip", type=float, default=2.0, help="CLAHE clip limit.")
    parser.add_argument("--clahe-tile", type=int, default=8, help="CLAHE tile grid size (NxN).")
    parser.add_argument("--p-low", type=float, default=1.0, help="Lower intensity percentile clip.")
    parser.add_argument("--p-high", type=float, default=99.0, help="Upper intensity percentile clip.")
    parser.add_argument("--gamma", type=float, default=0.95, help="Gamma correction factor.")
    parser.add_argument("--reg-type", type=str, default="js", choices=["js", "kl", "variance", "none"])
    parser.add_argument("--reg-weight", type=float, default=1.0)
    parser.add_argument("--sigma-t", type=float, default=1.5)
    parser.add_argument("--wing-weight", type=float, default=0.25)
    parser.add_argument("--val-ratio", type=float, default=0.10)
    parser.add_argument("--test-ratio", type=float, default=0.10)
    parser.add_argument("--num-workers", type=int, default=None, help="DataLoader workers (defaults to 0 on Windows CPU, 2 on CUDA).")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-pretrained", action="store_true")
    parser.add_argument("--amp", action="store_true", default=True)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--splits-dir", type=str, default=str(DEFAULT_SPLITS_DIR))
    parser.add_argument("--output-root", type=str, default=str(DEFAULT_RUNS_DIR))
    parser.add_argument("--run-name", type=str, default=None)
    parser.add_argument(
        "--max-samples",
        type=int,
        default=None,
        help="Optional cap on samples per split for quick smoke-testing.",
    )
    parser.add_argument(
        "--list-models",
        action="store_true",
        help="Print all supported and recommended backbone architectures and exit.",
    )
    args = parser.parse_args()

    if args.list_models:
        print("\nSupported & Recommended Deep CNN / Vision Backbones (with FPN + DSNT):")
        print("-" * 78)
        for name, desc in SUPPORTED_ARCHITECTURES.items():
            print(f"  {name:<20} : {desc}")
        return

    seed_everything(args.seed)

    arch_arg = args.arch.strip().lower()
    if arch_arg == "all":
        archs_to_run = list(ALL_PROPOSED_MODELS)
    elif "," in arch_arg:
        archs_to_run = [normalize_arch_name(a) for a in arch_arg.split(",") if a.strip()]
    else:
        archs_to_run = [normalize_arch_name(arch_arg)]

    views_to_run = ["ap", "la"] if args.view.lower() == "both" else [args.view.lower()]

    for arch_name in archs_to_run:
        for v in views_to_run:
            seed_everything(args.seed)
            train_single_view(args, view=v, arch_override=arch_name)


if __name__ == "__main__":
    main()
