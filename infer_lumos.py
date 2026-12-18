"""
LUMOS & Radiograph Inference Localizer (with Optional Ground-Truth Evaluation).

Re-runs landmark localization inference on your LUMOS dataset (or any radiograph folder)
and produces the exact output format of `lumos_vgg16_fpn_dsnt/`:
  - `<image_stem>.json`         : LabelMe 5.2.1 JSON with 16 landmarks (L1 top left .. L4 bottom right)
  - `<image_stem>_overlay.png`  : Visual overlay with color-coded L1-L4 landmarks & vertebral lines
  - `report.json`               : Master summary report (with `val_mre`, per-image predictions,
                                  and full MRE / SDR / PCK accuracy metrics if GT CSVs/JSONs exist)
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
from PIL import Image
import torch
import torchvision.transforms.functional as TF

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from configs.default_config import (
    DEFAULT_PREDICTIONS_ROOT,
    DEFAULT_RUNS_DIR,
    LANDMARK_NAMES,
    NUM_LANDMARKS,
)
from data.dataset2024 import IMAGENET_MEAN, IMAGENET_STD, parse_buu_csv_l1_to_l4
from data.preprocessing import PREPROCESS_MODES, RadiographPreprocessor
from dsntnn import pixel_to_normalized_coordinates
from models.backbones import normalize_arch_name
from models.localizer import LumbarDSNTLocalizer, build_localizer
from utils.metrics import LandmarkEvaluator
from utils.visualization import (
    check_out_of_bounds,
    save_labelme_json,
    save_overlay_image,
)


def load_optional_gt_coords(
    img_path: Path, gt_dir: Optional[Path] = None
) -> Optional[np.ndarray]:
    """Check if a matching ground-truth .csv (BUU-LSPINE format) or LabelMe .json exists."""
    search_dirs = [gt_dir, img_path.parent] if gt_dir is not None else [img_path.parent]

    for d in search_dirs:
        if d is None or not d.is_dir():
            continue
        csv_cand = d / f"{img_path.stem}.csv"
        if csv_cand.is_file():
            try:
                coords_16x2, _ = parse_buu_csv_l1_to_l4(csv_cand)
                return coords_16x2
            except Exception:
                pass

        json_cand = d / f"{img_path.stem}.json"
        if json_cand.is_file():
            try:
                with open(json_cand, "r", encoding="utf-8") as f:
                    data = json.load(f)
                shape_map = {
                    s["label"]: s["points"][0]
                    for s in data.get("shapes", [])
                    if "label" in s and s.get("points")
                }
                if all(lbl in shape_map for lbl in LANDMARK_NAMES):
                    pts = [shape_map[lbl][:2] for lbl in LANDMARK_NAMES]
                    return np.asarray(pts, dtype=np.float32)
            except Exception:
                pass

    return None


@torch.no_grad()
def run_lumos_inference(args: argparse.Namespace) -> Dict[str, Any]:
    device = torch.device(
        args.device
        if args.device
        else ("cuda" if torch.cuda.is_available() else "cpu")
    )

    ckpt_meta: Dict[str, Any] = {}
    if args.checkpoint and Path(args.checkpoint).is_file():
        try:
            ckpt_meta = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
        except TypeError:
            ckpt_meta = torch.load(args.checkpoint, map_location="cpu")
        arch = normalize_arch_name(args.arch or ckpt_meta.get("arch", "efficientnet_b0"))
        view = (args.view or ckpt_meta.get("view", "la")).lower()
        ckpt_img_size = ckpt_meta.get("image_size", [args.img_size, args.img_size])
        img_h, img_w = int(ckpt_img_size[0]), int(ckpt_img_size[1])
        fpn_channels = int(ckpt_meta.get("fpn_channels", args.fpn_channels))
        head_channels = int(ckpt_meta.get("head_channels", args.head_channels))
        val_mre_ckpt = ckpt_meta.get("val_mre", None)

        model = build_localizer(
            arch=arch,
            fpn_channels=fpn_channels,
            head_channels=head_channels,
            pretrained=False,
            checkpoint_path=args.checkpoint,
            device=device,
        )
    else:
        arch = normalize_arch_name(args.arch or "efficientnet_b0")
        view = (args.view or "la").lower()
        img_h, img_w = args.img_size, args.img_size
        val_mre_ckpt = None
        print(
            f"[WARNING] No trained checkpoint provided or found at '{args.checkpoint}'. "
            f"Initializing '{arch}' with ImageNet backbone weights for pipeline verification."
        )
        model = LumbarDSNTLocalizer(
            arch=arch,
            fpn_channels=args.fpn_channels,
            head_channels=args.head_channels,
            pretrained=not args.no_pretrained,
        ).to(device)

    if view == "lat":
        view = "la"

    prep_cfg = ckpt_meta.get("preprocess_config", {})
    prep_mode = args.preprocess or prep_cfg.get("preprocess_mode", "clahe")
    preprocessor = RadiographPreprocessor(
        mode=prep_mode,
        p_low=float(prep_cfg.get("p_low", 1.0)),
        p_high=float(prep_cfg.get("p_high", 99.0)),
        clahe_clip_limit=float(prep_cfg.get("clahe_clip_limit", 2.0)),
        clahe_tile_size=int(prep_cfg.get("clahe_tile_size", 8)),
        gamma=float(prep_cfg.get("gamma", 0.95)),
    )

    model.eval()

    source_dir = Path(args.source).resolve()
    output_dir = (
        Path(args.output).resolve()
        if args.output
        else (DEFAULT_PREDICTIONS_ROOT / f"lumos_{arch}_fpn_dsnt").resolve()
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    gt_dir = Path(args.gt_dir).resolve() if args.gt_dir else None

    img_exts = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
    image_paths = sorted(
        [
            p
            for p in source_dir.iterdir()
            if p.is_file()
            and p.suffix.lower() in img_exts
            and not p.stem.endswith("_overlay")
        ],
        key=lambda x: x.name,
    )
    if args.max_images is not None and args.max_images > 0:
        image_paths = image_paths[: args.max_images]

    if not image_paths:
        raise RuntimeError(f"No radiograph images found in source directory: {source_dir}")

    print("=" * 80)
    print(f"Running LUMOS / Lumbar Spine DSNT Localizer Inference")
    print(f"  Source Folder  : {source_dir} ({len(image_paths)} images)")
    print(f"  Output Folder  : {output_dir}")
    print(f"  Architecture   : {arch} + FPN + DSNT")
    print(f"  View           : {view}")
    print(f"  Device         : {device}")
    print("=" * 80)

    evaluator = LandmarkEvaluator(input_size=(img_h, img_w))
    has_any_gt = False
    predictions_list: List[Dict[str, Any]] = []

    for idx, img_path in enumerate(image_paths, start=1):
        with Image.open(img_path) as raw_img:
            rgb_img = raw_img.convert("RGB")
            orig_w, orig_h = rgb_img.size
            resized_img = rgb_img.resize((img_w, img_h), resample=Image.BILINEAR)
            resized_img = preprocessor(resized_img)

        img_tensor = TF.to_tensor(resized_img)
        img_tensor = TF.normalize(img_tensor, mean=IMAGENET_MEAN, std=IMAGENET_STD)
        img_batch = img_tensor.unsqueeze(0).to(device)

        orig_sizes_t = torch.tensor([[orig_h, orig_w]], dtype=torch.long)
        pred_out = model.predict_original_pixels(img_batch, orig_sizes=orig_sizes_t)

        coords_orig_px = pred_out["coords_orig_px"][0].cpu().numpy()  # (16, 2)
        coords_norm = pred_out["coords_norm"].cpu()                   # (1, 16, 2)

        oob = check_out_of_bounds(coords_orig_px, width=orig_w, height=orig_h)
        landmarks_dict = {
            LANDMARK_NAMES[k]: [
                float(coords_orig_px[k, 0]),
                float(coords_orig_px[k, 1]),
            ]
            for k in range(NUM_LANDMARKS)
        }

        # Optional Ground Truth lookup & evaluation
        gt_coords_px = load_optional_gt_coords(img_path, gt_dir=gt_dir)
        sample_mre_px: Optional[float] = None
        if gt_coords_px is not None:
            has_any_gt = True
            gt_px_t = torch.from_numpy(gt_coords_px).float().unsqueeze(0)
            gt_norm_t = pixel_to_normalized_coordinates(
                gt_px_t, size=(orig_h, orig_w)
            )
            evaluator.update(
                pred_norm=coords_norm,
                target_norm=gt_norm_t,
                orig_sizes=orig_sizes_t,
            )
            sample_mre_px = float(
                np.mean(np.linalg.norm(coords_orig_px - gt_coords_px, axis=-1))
            )

        # 1. Save per-image LabelMe JSON (`<stem>.json`)
        if not args.no_per_image_json:
            json_out_path = output_dir / f"{img_path.stem}.json"
            save_labelme_json(
                output_json_path=json_out_path,
                image_filename=img_path.name,
                width=orig_w,
                height=orig_h,
                coords_px=coords_orig_px,
                arch=arch,
                view=view,
            )

        # 2. Save per-image visual overlay (`<stem>_overlay.png`)
        if not args.no_overlay:
            overlay_out_path = output_dir / f"{img_path.stem}_overlay.png"
            save_overlay_image(
                image_path=img_path,
                output_overlay_path=overlay_out_path,
                coords_px=coords_orig_px,
                gt_coords_px=gt_coords_px if args.draw_gt else None,
                draw_endplate_lines=not args.no_lines,
                use_buu_labels=args.buu_labels,
            )

        pred_entry: Dict[str, Any] = {
            "image": img_path.name,
            "width": int(orig_w),
            "height": int(orig_h),
            "out_of_bounds": oob,
            "landmarks": landmarks_dict,
        }
        if sample_mre_px is not None:
            pred_entry["mre_orig_px"] = round(sample_mre_px, 3)
        predictions_list.append(pred_entry)

        if idx % 50 == 0 or idx == len(image_paths):
            print(f"  Processed [{idx}/{len(image_paths)}] images...")

    eval_summary = evaluator.summarize() if has_any_gt else None
    effective_val_mre = (
        eval_summary["val_mre"]
        if eval_summary is not None
        else (float(val_mre_ckpt) if val_mre_ckpt is not None else None)
    )

    report_payload: Dict[str, Any] = {
        "checkpoint": str(Path(args.checkpoint).resolve()) if args.checkpoint else None,
        "source": str(source_dir),
        "output": str(output_dir),
        "n_images": len(predictions_list),
        "arch": arch,
        "view": view,
        "val_mre": effective_val_mre,
    }
    if eval_summary is not None:
        report_payload["evaluation_metrics"] = {
            "val_mre": eval_summary["val_mre"],
            "mre_orig_px": eval_summary["mre_orig_px"],
            "std_orig_px": eval_summary["std_orig_px"],
            "median_orig_px": eval_summary["median_orig_px"],
            "endplate_angle_mae_deg": eval_summary["endplate_angle_mae_deg"],
            "accuracy_sdr_normalized": eval_summary["accuracy_sdr_normalized"],
            "accuracy_pck_orig_px": eval_summary["accuracy_pck_orig_px"],
            "per_vertebra": eval_summary["per_vertebra"],
            "per_line": eval_summary["per_line"],
        }
    report_payload["predictions"] = predictions_list

    report_path = output_dir / "report.json"
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report_payload, f, indent=2)

    print("-" * 80)
    print(f"Inference complete! Saved {len(predictions_list)} predictions to: {output_dir}")
    print(f"Master report written to: {report_path}")
    if eval_summary is not None:
        print(
            f"Ground-Truth Evaluation Summary:\n"
            f"  Normalized MRE (val_mre) : {eval_summary['val_mre']:.6f}\n"
            f"  Pixel MRE (orig px)      : {eval_summary['mre_orig_px']:.2f} ± {eval_summary['std_orig_px']:.2f} px\n"
            f"  Accuracy SDR@2.0%        : {eval_summary['accuracy_sdr_normalized']['SDR@2.0%']:.2f}%\n"
            f"  Accuracy PCK@20px        : {eval_summary['accuracy_pck_orig_px']['PCK@20px']:.2f}%"
        )
    print("-" * 80)
    return report_payload


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run Lumbar Spine DSNT Localizer Inference on LUMOS or dataset2024 images."
    )
    parser.add_argument(
        "--source",
        type=str,
        required=True,
        help="Directory containing input LUMOS (or dataset2024) radiograph images.",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Directory to save LabelMe JSONs, *_overlay.png images, and report.json (defaults to /nas_hcfc/debanshu001/Loc_LUMOS/lumos_<arch>_fpn_dsnt).",
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        default=str(DEFAULT_RUNS_DIR / "dataset2024_la_efficientnet_b0_fpn_dsnt" / "best.pt"),
        help="Path to trained best.pt checkpoint (default: /nas_hcfc/debanshu001/Loc_LUMOS/lumbar_landmark_dsnt/runs/dataset2024_la_efficientnet_b0_fpn_dsnt/best.pt).",
    )
    parser.add_argument(
        "--arch",
        type=str,
        default=None,
        help="Backbone architecture (efficientnet_b0, convnext_tiny / convxnet_tiny, etc.).",
    )
    parser.add_argument(
        "--view",
        type=str,
        default="la",
        choices=["ap", "la", "lat"],
        help="Radiograph view ('ap' or 'la'/'lat').",
    )
    parser.add_argument(
        "--gt-dir",
        type=str,
        default=None,
        help="Optional directory with ground-truth CSVs or JSONs to compute MRE and Accuracy.",
    )
    parser.add_argument("--img-size", type=int, default=512)
    parser.add_argument("--fpn-channels", type=int, default=256)
    parser.add_argument("--head-channels", type=int, default=128)
    parser.add_argument("--max-images", type=int, default=None)
    parser.add_argument("--no-overlay", action="store_true", help="Skip saving *_overlay.png images.")
    parser.add_argument("--no-per-image-json", action="store_true", help="Skip saving per-image LabelMe JSONs.")
    parser.add_argument("--no-lines", action="store_true", help="Only draw keypoint circles without endplate lines.")
    parser.add_argument("--draw-gt", action="store_true", help="Also draw ground-truth landmarks on overlay if available.")
    parser.add_argument("--buu-labels", action="store_true", help="Label points as L1a,1..L4b,2 instead of L1T..L4B.")
    parser.add_argument("--no-pretrained", action="store_true")
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument(
        "--preprocess",
        type=str,
        default=None,
        choices=list(PREPROCESS_MODES),
        help="Radiographic preprocessing mode (defaults to checkpoint's preprocess_mode or 'clahe').",
    )
    args = parser.parse_args()

    run_lumos_inference(args)


if __name__ == "__main__":
    main()
