"""
Standalone Evaluation Script for Lumbar Spine Landmark Localizer (L1a-L4b).

Computes and prints:
  - Total DSNT Loss, Euclidean Loss, JS/KL Regularization Loss
  - Mean Radial Error (MRE):
      * Normalized [0, 1] MRE (`val_mre`, matching `report.json`)
      * Original Radiograph Pixel MRE (`mre_orig_px` ± `std_orig_px`, `median_orig_px`)
      * Resized Input Pixel MRE (`mre_resized_px`)
  - Localization Accuracy (SDR / PCK):
      * Normalized: SDR@0.5%, SDR@1.0%, SDR@1.5%, SDR@2.0%, SDR@3.0%
      * Pixel: PCK@10px, PCK@20px, PCK@30px, PCK@40px
  - Endplate Line Orientation Error (Mean Absolute Angular Error in degrees)
  - Per-Vertebra (L1..L4) and Per-Line (L1a..L4b) breakdown table
"""

import argparse
import json
import sys
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from configs.default_config import DEFAULT_DATASET_ROOT, DEFAULT_SPLITS_DIR
from data.dataset2024 import build_dataloaders
from data.preprocessing import PREPROCESS_MODES, RadiographPreprocessor
from models.backbones import normalize_arch_name
from models.localizer import build_localizer
from train import evaluate_loader
from utils.losses import DSNTLandmarkLoss


def print_evaluation_summary(report: dict) -> None:
    print("\n" + "=" * 82)
    print(
        f"EVALUATION REPORT | View: {report.get('view', 'N/A').upper()} | "
        f"Arch: {report.get('arch', 'N/A')} | Split: {report.get('split', 'test')} "
        f"(N={report.get('num_samples', 0)})"
    )
    print("=" * 82)
    print(f"  Loss (Total DSNT)            : {report['loss']:.6f}")
    print(f"  Loss (Euclidean [-1,1])      : {report['loss_euc']:.6f}")
    print(f"  Loss (Heatmap JS Reg)        : {report['loss_reg']:.6f}")
    print("-" * 82)
    print(f"  Val MRE (Normalized [0, 1])  : {report['val_mre']:.6f} ± {report['val_mre_std']:.6f}")
    print(f"  MRE (Original Pixels)        : {report['mre_orig_px']:.2f} px ± {report['std_orig_px']:.2f} px")
    print(f"  Median RE (Original Pixels)  : {report['median_orig_px']:.2f} px")
    print(f"  MRE (Resized Input Pixels)   : {report['mre_resized_px']:.2f} px")
    print(f"  Endplate Angle MAE           : {report['endplate_angle_mae_deg']:.2f}°")
    print("-" * 82)
    print("  Localization Accuracy — Normalized SDR (% of landmarks within radial threshold):")
    for k, v in report["accuracy_sdr_normalized"].items():
        print(f"    {k:<12} : {v:6.2f}%")
    print("  Localization Accuracy — Original Pixel PCK:")
    for k, v in report["accuracy_pck_orig_px"].items():
        print(f"    {k:<12} : {v:6.2f}%")
    print("-" * 82)
    print(f"  {'Vertebra':<10} | {'Val MRE [0,1]':<15} | {'MRE (orig px)':<18} | {'SDR@2.0%':<10} | {'PCK@20px':<10}")
    print("  " + "-" * 74)
    for vert, stats in report["per_vertebra"].items():
        print(
            f"  {vert:<10} | {stats['val_mre']:<15.6f} | "
            f"{stats['mre_orig_px']:>7.2f} ± {stats['std_orig_px']:<6.2f} | "
            f"{stats['SDR@2.0%']:>7.2f}%  | {stats['PCK@20px']:>7.2f}%"
        )
    print("-" * 82)
    print(f"  {'Line':<10} | {'Val MRE [0,1]':<15} | {'MRE (orig px)':<15} | {'Angle MAE (°)':<15} | {'SDR@2.0%':<10}")
    print("  " + "-" * 74)
    for line_name, stats in report["per_line"].items():
        print(
            f"  {line_name:<10} | {stats['val_mre']:<15.6f} | "
            f"{stats['mre_orig_px']:<15.2f} | "
            f"{stats['angle_mae_deg']:<15.2f} | "
            f"{stats['SDR@2.0%']:>7.2f}%"
        )
    print("=" * 82 + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate a trained Lumbar Spine DSNT Localizer on dataset2024."
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        required=True,
        help="Path to trained checkpoint (e.g., runs/dataset2024_la_efficientnet_b0_fpn_dsnt/best.pt).",
    )
    parser.add_argument(
        "--dataset-root",
        type=str,
        default=str(DEFAULT_DATASET_ROOT),
        help="Path to dataset2024 directory (default: /nas_hcfc/debanshu001/Loc_LUMOS/dataset).",
    )
    parser.add_argument(
        "--view",
        type=str,
        default=None,
        choices=["ap", "la", "lat"],
        help="View to evaluate ('ap' or 'la'). Defaults to the view saved in checkpoint.",
    )
    parser.add_argument(
        "--arch",
        type=str,
        default=None,
        help="Architecture name. Defaults to the arch saved in checkpoint.",
    )
    parser.add_argument(
        "--split",
        type=str,
        default="test",
        choices=["train", "val", "test"],
        help="Which dataset split to evaluate (default: test).",
    )
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--img-size", type=int, default=None)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--splits-dir", type=str, default=str(DEFAULT_SPLITS_DIR))
    parser.add_argument("--output-json", type=str, default=None)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument(
        "--preprocess",
        type=str,
        default=None,
        choices=list(PREPROCESS_MODES),
        help="Override preprocessing mode (defaults to mode stored in checkpoint).",
    )
    args = parser.parse_args()

    device = torch.device(
        args.device
        if args.device
        else ("cuda" if torch.cuda.is_available() else "cpu")
    )

    try:
        ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    except TypeError:
        ckpt = torch.load(args.checkpoint, map_location="cpu")
    arch = normalize_arch_name(args.arch or ckpt.get("arch", "efficientnet_b0"))
    view = (args.view or ckpt.get("view", "la")).lower()
    if view == "lat":
        view = "la"

    ckpt_img_size = ckpt.get("image_size", [512, 512])
    img_h = args.img_size or int(ckpt_img_size[0])
    img_w = args.img_size or int(ckpt_img_size[1])
    fpn_channels = int(ckpt.get("fpn_channels", 256))
    head_channels = int(ckpt.get("head_channels", 128))

    prep_cfg = ckpt.get("preprocess_config", {})
    prep_mode = args.preprocess or prep_cfg.get("preprocess_mode", "clahe")
    preprocessor = RadiographPreprocessor(
        mode=prep_mode,
        p_low=float(prep_cfg.get("p_low", 1.0)),
        p_high=float(prep_cfg.get("p_high", 99.0)),
        clahe_clip_limit=float(prep_cfg.get("clahe_clip_limit", 2.0)),
        clahe_tile_size=int(prep_cfg.get("clahe_tile_size", 8)),
        gamma=float(prep_cfg.get("gamma", 0.95)),
    )

    model = build_localizer(
        arch=arch,
        fpn_channels=fpn_channels,
        head_channels=head_channels,
        pretrained=False,
        checkpoint_path=args.checkpoint,
        device=device,
    )

    train_loader, val_loader, test_loader, _ = build_dataloaders(
        dataset_root=args.dataset_root,
        view=view,
        image_size=(img_h, img_w),
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        splits_dir=args.splits_dir,
        max_samples=args.max_samples,
        preprocessor=preprocessor,
    )
    loader_map = {"train": train_loader, "val": val_loader, "test": test_loader}
    target_loader = loader_map[args.split]

    criterion = DSNTLandmarkLoss(reg_type="js", reg_weight=1.0, sigma_t=1.5)
    report = evaluate_loader(
        model=model,
        loader=target_loader,
        criterion=criterion,
        device=device,
        input_size=(img_h, img_w),
    )
    report["arch"] = arch
    report["view"] = view
    report["split"] = args.split
    report["checkpoint"] = str(Path(args.checkpoint).resolve())

    print_evaluation_summary(report)

    out_path = (
        Path(args.output_json)
        if args.output_json
        else Path(args.checkpoint).parent / f"eval_{args.split}_report.json"
    )
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(f"Saved detailed evaluation JSON to: {out_path}")


if __name__ == "__main__":
    main()
