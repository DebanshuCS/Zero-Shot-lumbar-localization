#!/usr/bin/env python3
"""
Stage 1 & 2 of LUMOS Pipeline:
  1. Export registered LUMOS DICOMs (`*_1.Dcm` = AP, `*_2.Dcm` = LAT) from
     `/nas_hcfc/debanshu001/Loc_LUMOS/lumos_registered` into:
       - `/nas_hcfc/debanshu001/Loc_LUMOS/Inferenced_LUMOS/AP/images`
       - `/nas_hcfc/debanshu001/Loc_LUMOS/Inferenced_LUMOS/LAT/images`
  2. Select the best trained model from `runs/benchmark_leaderboard.csv` (by lowest `val_mre`,
     defaulting to `efficientnet_b0` which achieved #1 MRE on both AP=0.007826 and LA=0.005307)
     and run DSNT landmark inference on both AP and LAT views.
  3. Export per-image LabelMe JSONs, visual overlays, BUU-format per-image `.csv` ground-truth
     coordinate files, and master `ap_landmarks_all.csv` / `lat_landmarks_all.csv`.
  4. Run `implant_screen_v6.py` (`run` + `coords`) on LAT and AP to detect metallic hardware
     (screws, rods, cages) and bone cement, generating:
       - `Inferenced_LUMOS/skip_coordinates.csv`  (coordinates & levels to SKIP)
       - `Inferenced_LUMOS/clean_coordinates.csv` (clean L1-L4 coordinates for training)
       - `Inferenced_LUMOS/patient_level_skip_manifest.csv`
  5. Prepare clean LUMOS localization ground-truth datasets (`AP` and `LAT`, excluding images with
     implant-distorted landmarks) and fine-tune separate AP and LAT DSNT localizers initialized
     from the best `best.pt` checkpoints.
"""

import argparse
import csv
import json
import shutil
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image
import torch
import torchvision.transforms.functional as TF

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from configs.default_config import (
    DEFAULT_RUNS_DIR,
    LANDMARK_NAMES,
    LINE_NAMES,
    NUM_LANDMARKS,
    REMOTE_BASE_DIR,
)
from data.dataset2024 import IMAGENET_MEAN, IMAGENET_STD
from data.preprocessing import RadiographPreprocessor
from models.backbones import normalize_arch_name
from models.localizer import build_localizer
from register_lumos_dcm import discover_lumos_patients, read_dicom_file
from utils.visualization import check_out_of_bounds, save_labelme_json, save_overlay_image
import implant_screen_v6


LEVELS = (1, 2, 3, 4)


def select_best_checkpoint(runs_dir: Path, view: str, preferred_arch: Optional[str] = None) -> Tuple[str, Path]:
    """Find the best trained checkpoint for `view` ('ap' or 'la') from `runs_dir`."""
    view_l = "la" if view.lower() in ("la", "lat") else "ap"

    if preferred_arch:
        arch_norm = normalize_arch_name(preferred_arch)
        cand = runs_dir / f"dataset2024_{view_l}_{arch_norm}_fpn_dsnt" / "best.pt"
        if cand.is_file():
            return arch_norm, cand

    # Check benchmark_leaderboard.csv for lowest val_mre
    lb_csv = runs_dir / "benchmark_leaderboard.csv"
    best_arch = None
    best_mre = float("inf")
    if lb_csv.is_file():
        with open(lb_csv, "r", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                r_view = row.get("view", "").strip().lower()
                if r_view == view_l:
                    try:
                        mre = float(row.get("val_mre", "inf"))
                    except ValueError:
                        continue
                    arch_cand = row.get("arch", "").strip()
                    ckpt_cand = runs_dir / f"dataset2024_{view_l}_{arch_cand}_fpn_dsnt" / "best.pt"
                    if ckpt_cand.is_file() and mre < best_mre:
                        best_mre = mre
                        best_arch = arch_cand

    if best_arch is not None:
        return best_arch, runs_dir / f"dataset2024_{view_l}_{best_arch}_fpn_dsnt" / "best.pt"

    # Fallback search across known model folders
    for arch_cand in ("efficientnet_b0", "convnextv2_tiny", "swin_t", "efficientnet_v2_s", "convnext_tiny"):
        ckpt_cand = runs_dir / f"dataset2024_{view_l}_{arch_cand}_fpn_dsnt" / "best.pt"
        if ckpt_cand.is_file():
            return arch_cand, ckpt_cand

    raise FileNotFoundError(f"Could not find any trained best.pt for view={view_l} in {runs_dir}")


def dcm_to_uint8_png(dcm_path: Path, dst_png: Path) -> Tuple[int, int]:
    """Convert a registered 16-bit LUMOS DICOM file to a normalized 8-bit grayscale PNG."""
    if dst_png.is_file():
        img = cv2.imread(str(dst_png), cv2.IMREAD_GRAYSCALE)
        if img is not None:
            return int(img.shape[1]), int(img.shape[0])

    meta = read_dicom_file(dcm_path)
    arr = meta["pixel_array"].astype(np.float32)
    valid = arr > 0
    if np.count_nonzero(valid) > 100:
        p1, p995 = np.percentile(arr[valid], [1.0, 99.5])
    else:
        p1, p995 = float(arr.min()), float(arr.max())
    if p995 <= p1:
        p995 = p1 + 1.0
    norm = np.clip((arr - p1) / (p995 - p1), 0.0, 1.0)
    u8 = np.round(norm * 255.0).astype(np.uint8)
    dst_png.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(dst_png), u8)
    return int(u8.shape[1]), int(u8.shape[0])


def save_buu_style_csv(csv_path: Path, coords_16x2: np.ndarray) -> None:
    """Save 16 landmarks in BUU-LSPINE 5-column CSV format (used by dataset2024.py)."""
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with open(csv_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        for i in range(0, 16, 2):
            lbl = LINE_NAMES[i // 2] if (i // 2) < len(LINE_NAMES) else f"L{(i//4)+1}"
            x1, y1 = float(coords_16x2[i, 0]), float(coords_16x2[i, 1])
            x2, y2 = float(coords_16x2[i + 1, 0]), float(coords_16x2[i + 1, 1])
            writer.writerow([f"{x1:.2f}", f"{y1:.2f}", f"{x2:.2f}", f"{y2:.2f}", lbl])


@torch.no_grad()
def run_view_inference(
    image_paths: List[Path],
    out_view_dir: Path,
    ckpt_path: Path,
    view_name: str,
    device: torch.device,
) -> Dict[str, np.ndarray]:
    """Run DSNT landmark localization on all images in `image_paths` and save JSONs, overlays, and CSVs."""
    try:
        ckpt_meta = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    except TypeError:
        ckpt_meta = torch.load(ckpt_path, map_location="cpu")

    arch = normalize_arch_name(ckpt_meta.get("arch", "efficientnet_b0"))
    ckpt_img_size = ckpt_meta.get("image_size", [512, 512])
    img_h, img_w = int(ckpt_img_size[0]), int(ckpt_img_size[1])
    fpn_channels = int(ckpt_meta.get("fpn_channels", 256))
    head_channels = int(ckpt_meta.get("head_channels", 128))

    model = build_localizer(
        arch=arch,
        fpn_channels=fpn_channels,
        head_channels=head_channels,
        pretrained=False,
        checkpoint_path=str(ckpt_path),
        device=device,
    )
    model.eval()

    prep_cfg = ckpt_meta.get("preprocess_config", {})
    preprocessor = RadiographPreprocessor(
        mode=prep_cfg.get("preprocess_mode", "clahe"),
        p_low=float(prep_cfg.get("p_low", 1.0)),
        p_high=float(prep_cfg.get("p_high", 99.0)),
        clahe_clip_limit=float(prep_cfg.get("clahe_clip_limit", 2.0)),
        clahe_tile_size=int(prep_cfg.get("clahe_tile_size", 8)),
        gamma=float(prep_cfg.get("gamma", 0.95)),
    )

    json_dir = out_view_dir / "landmarks_json"
    overlay_dir = out_view_dir / "overlays"
    buu_csv_dir = out_view_dir / "landmarks_csv"
    img_dir = out_view_dir / "images"
    for d in (json_dir, overlay_dir, buu_csv_dir, img_dir):
        d.mkdir(parents=True, exist_ok=True)

    coords_by_stem: Dict[str, np.ndarray] = {}
    master_rows: List[Dict[str, Any]] = []
    predictions_list: List[Dict[str, Any]] = []

    print(f"  [{view_name}] Running DSNT inference with {arch} ({ckpt_path.name}) on {len(image_paths)} images...")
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
        coords_by_stem[img_path.stem] = coords_orig_px

        # Save LabelMe JSON both in landmarks_json/ and next to image in images/ for implant_screen_v6
        json_path_1 = json_dir / f"{img_path.stem}.json"
        json_path_2 = img_dir / f"{img_path.stem}.json"
        save_labelme_json(
            output_json_path=json_path_1,
            image_filename=img_path.name,
            width=orig_w,
            height=orig_h,
            coords_px=coords_orig_px,
            arch=arch,
            view="la" if view_name.lower() in ("la", "lat") else "ap",
        )
        shutil.copy2(json_path_1, json_path_2)

        # Save BUU-style CSV
        save_buu_style_csv(buu_csv_dir / f"{img_path.stem}.csv", coords_orig_px)
        shutil.copy2(buu_csv_dir / f"{img_path.stem}.csv", img_dir / f"{img_path.stem}.csv")

        # Save visual overlay
        save_overlay_image(
            image_path=img_path,
            output_overlay_path=overlay_dir / f"{img_path.stem}_overlay.png",
            coords_px=coords_orig_px,
            draw_endplate_lines=True,
        )

        flat_row: Dict[str, Any] = {
            "image": img_path.name,
            "stem": img_path.stem,
            "view": view_name.upper(),
            "arch": arch,
            "width": orig_w,
            "height": orig_h,
        }
        landmarks_dict: Dict[str, List[float]] = {}
        for k in range(NUM_LANDMARKS):
            lname = LANDMARK_NAMES[k]
            lx, ly = float(coords_orig_px[k, 0]), float(coords_orig_px[k, 1])
            flat_row[f"{lname}_x"] = round(lx, 2)
            flat_row[f"{lname}_y"] = round(ly, 2)
            landmarks_dict[lname] = [round(lx, 2), round(ly, 2)]
        master_rows.append(flat_row)

        predictions_list.append(
            {
                "image": img_path.name,
                "width": orig_w,
                "height": orig_h,
                "out_of_bounds": check_out_of_bounds(coords_orig_px, width=orig_w, height=orig_h),
                "landmarks": landmarks_dict,
            }
        )

        if idx % 100 == 0 or idx == len(image_paths):
            print(f"    [{view_name}] Processed {idx}/{len(image_paths)} images", flush=True)

    master_csv = out_view_dir / f"{view_name.lower()}_landmarks_all.csv"
    if master_rows:
        with open(master_csv, "w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(master_rows[0].keys()))
            writer.writeheader()
            writer.writerows(master_rows)

    report_path = out_view_dir / "report.json"
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "checkpoint": str(ckpt_path),
                "arch": arch,
                "view": view_name.upper(),
                "val_mre_benchmark": ckpt_meta.get("val_mre", None),
                "n_images": len(predictions_list),
                "predictions": predictions_list,
            },
            f,
            indent=2,
        )

    return coords_by_stem


def run_implant_screening_on_view(
    img_dir: Path,
    lm_dir: Path,
    screen_out_dir: Path,
    ap_lm_dir: Optional[Path] = None,
) -> Path:
    """Invoke `implant_screen_v6.py` (`run` and `coords`) on a view folder."""
    screen_out_dir.mkdir(parents=True, exist_ok=True)
    parser = implant_screen_v6.build_parser()
    cmd_args = [
        "run",
        "--images",
        str(img_dir),
        "--landmarks",
        str(lm_dir),
        "--out",
        str(screen_out_dir),
    ]
    if ap_lm_dir is not None and ap_lm_dir.is_dir():
        cmd_args.extend(["--ap-landmarks", str(ap_lm_dir)])
    ns_run = parser.parse_args(cmd_args)
    implant_screen_v6.cmd_run(ns_run)

    coords_dir = screen_out_dir / "coords"
    ns_coords = parser.parse_args(
        [
            "coords",
            "--masks",
            str(screen_out_dir / "masks"),
            "--out",
            str(coords_dir),
        ]
    )
    implant_screen_v6.cmd_coords(ns_coords)
    return screen_out_dir / "boxes_v6.csv"


def extract_patient_id_from_image_name(image_name: str) -> str:
    """Extract `lumos_x_001` from `lumos_x_001_1.png` or `lumos_x_001_2.png`."""
    stem = Path(image_name).stem
    if stem.endswith("_1") or stem.endswith("_2"):
        return stem[:-2]
    return stem


def combine_skip_and_clean_csvs(
    ap_boxes_csv: Path,
    lat_boxes_csv: Path,
    inferenced_root: Path,
    ap_coords_by_stem: Dict[str, np.ndarray],
    lat_coords_by_stem: Dict[str, np.ndarray],
) -> Tuple[Path, Path, Path]:
    """Merge AP and LAT `boxes_v6.csv` outputs into patient-synchronized skip and clean CSVs."""
    ap_rows: Dict[Tuple[str, str], Dict[str, str]] = {}
    lat_rows: Dict[Tuple[str, str], Dict[str, str]] = {}

    if ap_boxes_csv.is_file():
        with open(ap_boxes_csv, "r", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                pid = extract_patient_id_from_image_name(r["image"])
                ap_rows[(pid, r["level"])] = r

    if lat_boxes_csv.is_file():
        with open(lat_boxes_csv, "r", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                pid = extract_patient_id_from_image_name(r["image"])
                lat_rows[(pid, r["level"])] = r

    all_keys = sorted(set(ap_rows.keys()) | set(lat_rows.keys()))

    skip_records: List[Dict[str, Any]] = []
    clean_records: List[Dict[str, Any]] = []
    manifest_records: List[Dict[str, Any]] = []

    image_has_any_skip_ap: Dict[str, int] = {}
    image_has_any_skip_lat: Dict[str, int] = {}

    for pid, level in all_keys:
        ra = ap_rows.get((pid, level), {})
        rl = lat_rows.get((pid, level), {})

        skip_ap = int(ra.get("skip", 0) or 0)
        skip_lat = int(rl.get("skip", 0) or 0)
        # If either LAT or AP flags hardware/cement at level L_k, skip that vertebra!
        skip_combined = int(skip_lat == 1 or skip_ap == 1)

        hw_score_lat = float(rl.get("hw_score", 0.0) or 0.0)
        hw_score_ap = float(ra.get("hw_score", 0.0) or 0.0)
        status_lat = rl.get("status", "clean")
        status_ap = ra.get("status", "clean")
        combined_status = (
            status_lat
            if status_lat in ("metal", "cement")
            else (status_ap if status_ap in ("metal", "cement") else status_lat)
        )

        rec = {
            "patient_id": pid,
            "level": level,
            "skip": skip_combined,
            "skip_lat": skip_lat,
            "skip_ap": skip_ap,
            "status": combined_status,
            "status_lat": status_lat,
            "status_ap": status_ap,
            "hw_score_lat": round(hw_score_lat, 3),
            "hw_score_ap": round(hw_score_ap, 3),
            "reason_lat": rl.get("reason", ""),
            "reason_ap": ra.get("reason", ""),
            "ap_image": ra.get("image", f"{pid}_1.png"),
            "lat_image": rl.get("image", f"{pid}_2.png"),
            "ap_TL_x": ra.get("TL_x", ""),
            "ap_TL_y": ra.get("TL_y", ""),
            "ap_TR_x": ra.get("TR_x", ""),
            "ap_TR_y": ra.get("TR_y", ""),
            "ap_BR_x": ra.get("BR_x", ""),
            "ap_BR_y": ra.get("BR_y", ""),
            "ap_BL_x": ra.get("BL_x", ""),
            "ap_BL_y": ra.get("BL_y", ""),
            "lat_TL_x": rl.get("TL_x", ""),
            "lat_TL_y": rl.get("TL_y", ""),
            "lat_TR_x": rl.get("TR_x", ""),
            "lat_TR_y": rl.get("TR_y", ""),
            "lat_BR_x": rl.get("BR_x", ""),
            "lat_BR_y": rl.get("BR_y", ""),
            "lat_BL_x": rl.get("BL_x", ""),
            "lat_BL_y": rl.get("BL_y", ""),
        }
        manifest_records.append(rec)
        if skip_combined == 1:
            skip_records.append(rec)
        else:
            clean_records.append(rec)

        if ra.get("image"):
            stem_a = Path(ra["image"]).stem
            image_has_any_skip_ap[stem_a] = image_has_any_skip_ap.get(stem_a, 0) + skip_combined
        if rl.get("image"):
            stem_l = Path(rl["image"]).stem
            image_has_any_skip_lat[stem_l] = image_has_any_skip_lat.get(stem_l, 0) + skip_combined

    skip_csv_path = inferenced_root / "skip_coordinates.csv"
    clean_csv_path = inferenced_root / "clean_coordinates.csv"
    manifest_csv_path = inferenced_root / "patient_level_skip_manifest.csv"

    fieldnames = list(manifest_records[0].keys()) if manifest_records else ["patient_id", "level", "skip"]
    for path, rows in (
        (skip_csv_path, skip_records),
        (clean_csv_path, clean_records),
        (manifest_csv_path, manifest_records),
    ):
        with open(path, "w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)

    # Prepare clean localization ground-truth folders (16-landmark BUU CSVs with snapped coordinates)
    # for fine-tuning AP and LAT localizers on clean LUMOS images
    clean_gt_root = inferenced_root / "clean_localization_gt"
    clean_splits_dir = clean_gt_root / "splits"
    clean_splits_dir.mkdir(parents=True, exist_ok=True)

    for view_tag, ds_subfolder, view_rows, coords_map, skip_counts in (
        ("AP", "AP", ap_rows, ap_coords_by_stem, image_has_any_skip_ap),
        ("LAT", "LA", lat_rows, lat_coords_by_stem, image_has_any_skip_lat),
    ):
        gt_dir = clean_gt_root / ds_subfolder
        gt_dir.mkdir(parents=True, exist_ok=True)
        legacy_gt_dir = inferenced_root / view_tag / "clean_localization_gt"
        legacy_gt_dir.mkdir(parents=True, exist_ok=True)
        src_img_dir = inferenced_root / view_tag / "images"
        clean_samples: List[Dict[str, str]] = []

        for stem, orig_coords_16x2 in sorted(coords_map.items()):
            # Only include completely clean spine images (0 skipped levels) as ground-truth for localizer fine-tuning
            if skip_counts.get(stem, 0) > 0:
                continue
            pid = extract_patient_id_from_image_name(stem)
            refined_16x2 = orig_coords_16x2.copy()

            # Update with snapped clean box corners from implant_screen_v6 if available
            for k_idx, k in enumerate(LEVELS):
                r_box = view_rows.get((pid, f"L{k}"))
                if r_box and r_box.get("TL_x", "") != "":
                    tl = [float(r_box["TL_x"]), float(r_box["TL_y"])]
                    tr = [float(r_box["TR_x"]), float(r_box["TR_y"])]
                    br = [float(r_box["BR_x"]), float(r_box["BR_y"])]
                    bl = [float(r_box["BL_x"]), float(r_box["BL_y"])]
                    base = k_idx * 4
                    refined_16x2[base + 0] = tl
                    refined_16x2[base + 1] = tr
                    refined_16x2[base + 2] = bl
                    refined_16x2[base + 3] = br

            src_png = src_img_dir / f"{stem}.png"
            dst_png = gt_dir / f"{stem}.png"
            dst_csv = gt_dir / f"{stem}.csv"
            if src_png.is_file() and not dst_png.exists():
                shutil.copy2(src_png, dst_png)
            save_buu_style_csv(dst_csv, refined_16x2)
            # Also save in Inferenced_LUMOS/<VIEW>/clean_localization_gt/
            if src_png.is_file() and not (legacy_gt_dir / f"{stem}.png").exists():
                shutil.copy2(src_png, legacy_gt_dir / f"{stem}.png")
            save_buu_style_csv(legacy_gt_dir / f"{stem}.csv", refined_16x2)

            clean_samples.append(
                {
                    "id": stem,
                    "image_path": str(dst_png.resolve()),
                    "csv_path": str(dst_csv.resolve()),
                    "view": ds_subfolder.lower(),
                }
            )

        # Save train/val/test split JSON (80/10/10) matching data/dataset2024.py schema
        n_clean = len(clean_samples)
        n_train = max(1, int(round(n_clean * 0.80)))
        n_val = max(1, int(round(n_clean * 0.10)))
        split_payload = {
            "train": clean_samples[:n_train],
            "val": clean_samples[n_train : n_train + n_val],
            "test": clean_samples[n_train + n_val :] if (n_train + n_val) < n_clean else clean_samples[-max(1, n_val):],
        }
        split_file = clean_splits_dir / f"{ds_subfolder.lower()}_splits.json"
        with open(split_file, "w", encoding="utf-8") as f:
            json.dump(split_payload, f, indent=2)

    print(
        f"  [Skip/Clean Summary] Total compartments: {len(manifest_records)} | "
        f"Clean (skip=0): {len(clean_records)} | Skipped (skip=1): {len(skip_records)}"
    )
    print(f"    -> Skip coordinates CSV  : {skip_csv_path}")
    print(f"    -> Clean coordinates CSV : {clean_csv_path}")
    return skip_csv_path, clean_csv_path, manifest_csv_path


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run LUMOS AP & LAT Inference, Implant/Cement Screening (v6), and Clean GT Export."
    )
    parser.add_argument(
        "--registered-root",
        type=str,
        default=str(REMOTE_BASE_DIR / "lumos_registered"),
        help="Path to registered LUMOS DICOM dataset (default: /nas_hcfc/debanshu001/Loc_LUMOS/lumos_registered).",
    )
    parser.add_argument(
        "--output-root",
        type=str,
        default=str(REMOTE_BASE_DIR / "Inferenced_LUMOS"),
        help="Output root directory (default: /nas_hcfc/debanshu001/Loc_LUMOS/Inferenced_LUMOS).",
    )
    parser.add_argument(
        "--runs-dir",
        type=str,
        default=str(DEFAULT_RUNS_DIR),
        help="Directory containing trained benchmark model runs.",
    )
    parser.add_argument(
        "--arch",
        type=str,
        default=None,
        help="Optional specific architecture to use (default: auto-select #1 lowest val_mre from benchmark_leaderboard.csv).",
    )
    parser.add_argument(
        "--max-patients",
        type=int,
        default=None,
        help="Optional cap on number of patients for smoke testing.",
    )
    parser.add_argument("--device", type=str, default=None, help="Device ('cuda' or 'cpu').")
    args = parser.parse_args()

    t0 = time.time()
    reg_root = Path(args.registered_root).resolve()
    out_root = Path(args.output_root).resolve()
    runs_dir = Path(args.runs_dir).resolve()
    # Fallback to parent/runs if runs_dir doesn't have benchmark_leaderboard.csv
    if not (runs_dir / "benchmark_leaderboard.csv").is_file() and (REMOTE_BASE_DIR / "runs" / "benchmark_leaderboard.csv").is_file():
        runs_dir = (REMOTE_BASE_DIR / "runs").resolve()

    device = torch.device(
        args.device if args.device else ("cuda" if torch.cuda.is_available() else "cpu")
    )

    ap_dir = out_root / "AP"
    lat_dir = out_root / "LAT"
    ap_img_dir = ap_dir / "images"
    lat_img_dir = lat_dir / "images"
    ap_img_dir.mkdir(parents=True, exist_ok=True)
    lat_img_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 84)
    print("STAGE 1 & 2: LUMOS AP & LAT DSNT INFERENCE + IMPLANT/CEMENT SCREENING (v6)")
    print(f"  Registered LUMOS Root : {reg_root}")
    print(f"  Inferenced Output Dir : {out_root} (AP/ & LAT/)")
    print(f"  Runs Directory        : {runs_dir}")
    print(f"  Device                : {device}")
    print("=" * 84)

    _, patients = discover_lumos_patients(reg_root)
    if args.max_patients is not None and args.max_patients > 0:
        patients = patients[: args.max_patients]

    print(f"[Step 1/4] Exporting {len(patients)} registered patients (.Dcm -> 8-bit PNG) into AP/images and LAT/images...")
    ap_pngs: List[Path] = []
    lat_pngs: List[Path] = []
    for idx, pat in enumerate(patients, start=1):
        if pat["ap_dcm"] is not None:
            dst_ap = ap_img_dir / f"{pat['ap_dcm'].stem}.png"
            dcm_to_uint8_png(pat["ap_dcm"], dst_ap)
            ap_pngs.append(dst_ap)
        if pat["la_dcm"] is not None:
            dst_lat = lat_img_dir / f"{pat['la_dcm'].stem}.png"
            dcm_to_uint8_png(pat["la_dcm"], dst_lat)
            lat_pngs.append(dst_lat)
        if idx % 100 == 0 or idx == len(patients):
            print(f"  Exported [{idx}/{len(patients)}] patients (AP={len(ap_pngs)}, LAT={len(lat_pngs)})", flush=True)

    ap_arch, ap_ckpt = select_best_checkpoint(runs_dir, view="ap", preferred_arch=args.arch)
    lat_arch, lat_ckpt = select_best_checkpoint(runs_dir, view="la", preferred_arch=args.arch)
    print(f"[Step 2/4] Selected Best Models:")
    print(f"  -> Best AP  Model : {ap_arch} ({ap_ckpt})")
    print(f"  -> Best LAT Model : {lat_arch} ({lat_ckpt})")

    ap_coords_map = run_view_inference(ap_pngs, ap_dir, ap_ckpt, view_name="AP", device=device)
    lat_coords_map = run_view_inference(lat_pngs, lat_dir, lat_ckpt, view_name="LAT", device=device)

    print("[Step 3/4] Running implant_screen_v6.py on LAT and AP to flag implants & bone cement...")
    lat_boxes_csv = run_implant_screening_on_view(
        img_dir=lat_img_dir,
        lm_dir=lat_dir / "landmarks_json",
        screen_out_dir=lat_dir / "implant_screen",
        ap_lm_dir=ap_dir / "landmarks_json",
    )
    ap_boxes_csv = run_implant_screening_on_view(
        img_dir=ap_img_dir,
        lm_dir=ap_dir / "landmarks_json",
        screen_out_dir=ap_dir / "implant_screen",
    )

    print("[Step 4/4] Generating unified skip_coordinates.csv, clean_coordinates.csv & clean localization GT...")
    combine_skip_and_clean_csvs(
        ap_boxes_csv=ap_boxes_csv,
        lat_boxes_csv=lat_boxes_csv,
        inferenced_root=out_root,
        ap_coords_by_stem=ap_coords_map,
        lat_coords_by_stem=lat_coords_map,
    )

    print("=" * 84)
    print(f"STAGE 1 & 2 COMPLETE in {time.time() - t0:.1f}s! Outputs saved to: {out_root}")
    print("=" * 84)


if __name__ == "__main__":
    main()
