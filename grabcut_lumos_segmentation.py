#!/usr/bin/env python3
"""
Stage 3 of LUMOS Pipeline:
Picture-Based Vertebra Localization & Segmentation via GrabCut (AP & LAT Views).

Uses pure image-processing techniques (CLAHE + Bilateral Cortical Edge Preservation +
Quad-Prior Trimap Initialization + OpenCV GrabCut + Morphological Contour Refinement)
to produce accurate vertebral body segmentation masks and isolated per-vertebra crops
from both AP and LAT radiographs in `/nas_hcfc/debanshu001/Loc_LUMOS/Inferenced_LUMOS`.

Crucially:
  - Clean vertebrae (`skip == 0`) are saved to `crops_clean/` and indexed in
    `Inferenced_LUMOS/grabcut_clean_vertebrae_dataset.csv` for downstream Osteoporosis /
    Osteopenia / Normal training.
  - Implant / Bone-Cement vertebrae (`skip == 1`) are quarantined in `crops_skipped/`
    and excluded from training.
"""

import argparse
import csv
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from configs.default_config import REMOTE_BASE_DIR
from implant_screen_v6 import order_corners, poly_mask


LEVELS = (1, 2, 3, 4)
CLEAN_COLOR = (0, 210, 0)     # Green for clean GrabCut-segmented vertebra
SKIP_COLOR = (0, 0, 255)      # Red for skipped (implant/cement) vertebra
PRIOR_COLOR = (255, 200, 0)   # Cyan-blue for initial quad prior


def build_pseudo_rgb_for_grabcut(gray_crop: np.ndarray) -> np.ndarray:
    """Create a 3-channel edge-and-contrast enhanced representation of a grayscale X-ray crop for GrabCut GMMs."""
    clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(4, 4)).apply(gray_crop)
    bilat = cv2.bilateralFilter(clahe, d=7, sigmaColor=35, sigmaSpace=35)
    gx = cv2.Sobel(bilat.astype(np.float32), cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(bilat.astype(np.float32), cv2.CV_32F, 0, 1, ksize=3)
    grad = np.hypot(gx, gy)
    g_max = float(np.percentile(grad, 98)) + 1e-5
    grad_u8 = np.clip((grad / g_max) * 255.0, 0.0, 255.0).astype(np.uint8)
    edge_boost = cv2.addWeighted(bilat, 0.85, grad_u8, 0.15, 0)
    return np.stack([clahe, bilat, edge_boost], axis=-1)


def segment_single_vertebra_grabcut(
    gray_full: np.ndarray,
    quad_full: np.ndarray,
    hw_mask_full: Optional[np.ndarray] = None,
    gc_iters: int = 5,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Dict[str, Any]]:
    """Run GrabCut initialized from `quad_full` (4x2 TL,TR,BR,BL) on a local ROI around the vertebra.

    Returns:
      - `full_mask` (bool array of shape HxW)
      - `contour_pts` (Nx2 float32 polygon in full-image coordinates)
      - `refined_box` (4x2 float32 TL,TR,BR,BL in full-image coordinates)
      - `stats` dict (iou_with_prior, area_px, grabcut_converged)
    """
    h, w = gray_full.shape
    quad = order_corners(quad_full)
    prior_full_mask = poly_mask((h, w), quad)
    prior_area = max(int(prior_full_mask.sum()), 1)

    # Compute local padded ROI around quad
    x_min_q, y_min_q = quad.min(axis=0)
    x_max_q, y_max_q = quad.max(axis=0)
    qw = max(float(x_max_q - x_min_q), 16.0)
    qh = max(float(y_max_q - y_min_q), 16.0)
    pad_x = int(round(0.45 * qw))
    pad_y = int(round(0.45 * qh))

    x0 = max(0, int(np.floor(x_min_q)) - pad_x)
    y0 = max(0, int(np.floor(y_min_q)) - pad_y)
    x1 = min(w, int(np.ceil(x_max_q)) + pad_x)
    y1 = min(h, int(np.ceil(y_max_q)) + pad_y)

    crop_g = gray_full[y0:y1, x0:x1]
    ch, cw = crop_g.shape
    quad_local = quad - np.array([x0, y0], dtype=np.float32)

    # Construct 4-state GrabCut trimap
    prior_local = poly_mask((ch, cw), quad_local).astype(np.uint8)
    k_dil = max(5, int(round(0.22 * min(qw, qh))) | 1)
    k_ero = max(5, int(round(0.28 * min(qw, qh))) | 1)
    el_dil = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_dil, k_dil))
    el_ero = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_ero, k_ero))

    outer_band = cv2.dilate(prior_local, el_dil) > 0
    inner_core = cv2.erode(prior_local, el_ero) > 0

    trimap = np.full((ch, cw), cv2.GC_BGD, dtype=np.uint8)
    trimap[outer_band] = cv2.GC_PR_BGD
    trimap[prior_local > 0] = cv2.GC_PR_FGD

    # Definite foreground: inner core pixels with bone-like intensity
    if np.count_nonzero(inner_core) > 25:
        bone_floor = np.percentile(crop_g[inner_core], 25)
        definite_fg = inner_core & (crop_g >= bone_floor)
        if np.count_nonzero(definite_fg) > 15:
            trimap[definite_fg] = cv2.GC_FGD
        else:
            trimap[inner_core] = cv2.GC_FGD

    # Exclude metallic hardware from foreground if hardware mask is provided
    if hw_mask_full is not None:
        hw_local = hw_mask_full[y0:y1, x0:x1] > 0
        if np.any(hw_local) and np.mean(hw_local[prior_local > 0]) < 0.70:
            trimap[hw_local] = cv2.GC_BGD

    rgb_crop = build_pseudo_rgb_for_grabcut(crop_g)
    bgd_model = np.zeros((1, 65), np.float64)
    fgd_model = np.zeros((1, 65), np.float64)

    converged = False
    try:
        cv2.grabCut(
            rgb_crop,
            trimap,
            None,
            bgd_model,
            fgd_model,
            iterCount=gc_iters,
            mode=cv2.GC_INIT_WITH_MASK,
        )
        fg_local = ((trimap == cv2.GC_FGD) | (trimap == cv2.GC_PR_FGD)).astype(np.uint8)

        # Smooth & keep largest connected component overlapping prior
        k_close = max(5, int(round(0.08 * min(qw, qh))) | 1)
        fg_local = cv2.morphologyEx(
            fg_local,
            cv2.MORPH_CLOSE,
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_close, k_close)),
        )
        n_cc, labels_cc, stats_cc, _ = cv2.connectedComponentsWithStats(fg_local)
        best_cc = 0
        best_overlap = 0
        for cc_i in range(1, n_cc):
            ov = int(np.sum((labels_cc == cc_i) & (prior_local > 0)))
            if ov > best_overlap:
                best_overlap = ov
                best_cc = cc_i

        if best_cc > 0:
            fg_local = (labels_cc == best_cc).astype(np.uint8)
            # Fill internal holes inside vertebral body
            cnts = cv2.findContours(fg_local, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[-2]
            if cnts:
                fg_filled = np.zeros_like(fg_local)
                cv2.drawContours(fg_filled, [max(cnts, key=cv2.contourArea)], -1, 1, thickness=-1)
                fg_local = fg_filled

        area_ratio = float(fg_local.sum()) / float(prior_area)
        if 0.42 <= area_ratio <= 1.55:
            converged = True
        else:
            fg_local = prior_local.copy()
    except Exception:
        fg_local = prior_local.copy()

    full_mask = np.zeros((h, w), dtype=bool)
    full_mask[y0:y1, x0:x1] = fg_local.astype(bool)

    cnts = cv2.findContours(fg_local, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[-2]
    if cnts:
        main_cnt = max(cnts, key=cv2.contourArea)
        eps = 0.006 * cv2.arcLength(main_cnt, True)
        approx_poly = cv2.approxPolyDP(main_cnt, eps, True).reshape(-1, 2).astype(np.float32)
        approx_poly += np.array([x0, y0], dtype=np.float32)
        rect_box = order_corners(cv2.boxPoints(cv2.minAreaRect(main_cnt)) + np.array([x0, y0], dtype=np.float32))
    else:
        approx_poly = quad.copy()
        rect_box = quad.copy()

    inter = int((full_mask & prior_full_mask).sum())
    union = max(int((full_mask | prior_full_mask).sum()), 1)
    iou_prior = float(inter) / float(union)

    return (
        full_mask,
        approx_poly,
        rect_box,
        {
            "grabcut_converged": int(converged),
            "iou_with_prior": round(iou_prior, 4),
            "area_px": int(full_mask.sum()),
        },
    )


def save_vertebra_crop(
    gray_full: np.ndarray,
    vert_mask: np.ndarray,
    out_raw_path: Path,
    out_masked_path: Path,
    crop_size: int = 224,
) -> None:
    """Save 224x224 CLAHE-enhanced ROI crop and GrabCut-masked vertebra crop."""
    ys, xs = np.where(vert_mask)
    h, w = gray_full.shape
    if len(ys) < 10:
        return

    y0, y1 = int(ys.min()), int(ys.max())
    x0, x1 = int(xs.min()), int(xs.max())
    bh, bw = max(y1 - y0, 8), max(x1 - x0, 8)
    pad_y, pad_x = int(round(0.12 * bh)), int(round(0.12 * bw))
    cy0, cy1 = max(0, y0 - pad_y), min(h, y1 + pad_y)
    cx0, cx1 = max(0, x0 - pad_x), min(w, x1 + pad_x)

    roi_g = gray_full[cy0:cy1, cx0:cx1]
    roi_m = vert_mask[cy0:cy1, cx0:cx1]

    clahe_roi = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 4)).apply(roi_g)
    # Soft background suppression outside GrabCut mask (retains cortical rim + trabecular interior)
    soft_mask = cv2.GaussianBlur(roi_m.astype(np.float32), (5, 5), 1.2)
    masked_roi = np.round(clahe_roi.astype(np.float32) * (0.15 + 0.85 * soft_mask)).astype(np.uint8)

    raw_resized = cv2.resize(clahe_roi, (crop_size, crop_size), interpolation=cv2.INTER_AREA)
    masked_resized = cv2.resize(masked_roi, (crop_size, crop_size), interpolation=cv2.INTER_AREA)

    out_raw_path.parent.mkdir(parents=True, exist_ok=True)
    out_masked_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_raw_path), raw_resized)
    cv2.imwrite(str(out_masked_path), masked_resized)


def process_view_grabcut(
    inferenced_root: Path,
    view_name: str,
    combined_skip_lookup: Dict[Tuple[str, str], Dict[str, Any]],
    crop_size: int = 224,
    gc_iters: int = 5,
    max_images: Optional[int] = None,
) -> List[Dict[str, Any]]:
    """Run GrabCut segmentation across all images in `Inferenced_LUMOS/<VIEW>`."""
    view_dir = inferenced_root / view_name
    img_dir = view_dir / "images"
    boxes_csv = view_dir / "implant_screen" / "boxes_v6.csv"
    hw_masks_dir = view_dir / "implant_screen" / "masks"

    gc_root = view_dir / "grabcut"
    masks_dir = gc_root / "masks"
    overlays_dir = gc_root / "overlays"
    json_dir = gc_root / "json"
    crops_clean_dir = gc_root / "crops_clean"
    crops_skip_dir = gc_root / "crops_skipped"
    for d in (masks_dir, overlays_dir, json_dir, crops_clean_dir, crops_skip_dir):
        d.mkdir(parents=True, exist_ok=True)

    if not boxes_csv.is_file():
        raise FileNotFoundError(f"Missing {boxes_csv}. Run Stage 1 & 2 (run_lumos_ap_lat_pipeline.py) first.")

    # Group boxes_v6 rows by image filename
    by_image: Dict[str, Dict[int, Dict[str, str]]] = {}
    with open(boxes_csv, "r", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            lvl_str = r.get("level", "")
            if lvl_str.startswith("L") and len(lvl_str) == 2 and lvl_str[1].isdigit():
                by_image.setdefault(r["image"], {})[int(lvl_str[1])] = r

    image_names = sorted(by_image.keys())
    if max_images is not None and max_images > 0:
        image_names = image_names[:max_images]

    view_records: List[Dict[str, Any]] = []
    print(f"  [{view_name}] Running GrabCut vertebral segmentation on {len(image_names)} images...")

    for idx, img_name in enumerate(image_names, start=1):
        img_path = img_dir / img_name
        if not img_path.is_file():
            continue
        gray = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
        if gray is None:
            continue
        h, w = gray.shape
        stem = Path(img_name).stem
        pid = stem[:-2] if (stem.endswith("_1") or stem.endswith("_2")) else stem

        hw_path = hw_masks_dir / f"{stem}_hardware.png"
        hw_mask = cv2.imread(str(hw_path), cv2.IMREAD_GRAYSCALE) if hw_path.is_file() else None

        label_map = np.zeros((h, w), dtype=np.uint8)
        overlay = cv2.cvtColor(gray, cv2.IMREAD_COLOR if gray.ndim == 3 else cv2.COLOR_GRAY2BGR)
        tint_layer = overlay.copy()
        json_shapes: List[Dict[str, Any]] = []

        for k in LEVELS:
            r_box = by_image[img_name].get(k)
            if not r_box or r_box.get("TL_x", "") == "":
                continue
            quad = np.array(
                [
                    [float(r_box["TL_x"]), float(r_box["TL_y"])],
                    [float(r_box["TR_x"]), float(r_box["TR_y"])],
                    [float(r_box["BR_x"]), float(r_box["BR_y"])],
                    [float(r_box["BL_x"]), float(r_box["BL_y"])],
                ],
                dtype=np.float32,
            )

            comb_info = combined_skip_lookup.get((pid, f"L{k}"), {})
            skip_flag = int(comb_info.get("skip", r_box.get("skip", 0)) or 0)
            status_str = comb_info.get("status", r_box.get("status", "clean"))

            vert_mask, poly_pts, rect_box, gc_stats = segment_single_vertebra_grabcut(
                gray_full=gray,
                quad_full=quad,
                hw_mask_full=hw_mask,
                gc_iters=gc_iters,
            )

            label_map[vert_mask] = k
            color = SKIP_COLOR if skip_flag == 1 else CLEAN_COLOR
            tint_layer[vert_mask] = color

            # Save isolated vertebra crop into crops_clean/ (if skip==0) or crops_skipped/ (if skip==1)
            target_crop_dir = crops_skip_dir if skip_flag == 1 else crops_clean_dir
            crop_raw_path = target_crop_dir / f"{pid}_{view_name.lower()}_L{k}.png"
            crop_masked_path = target_crop_dir / f"{pid}_{view_name.lower()}_L{k}_masked.png"
            save_vertebra_crop(
                gray_full=gray,
                vert_mask=vert_mask,
                out_raw_path=crop_raw_path,
                out_masked_path=crop_masked_path,
                crop_size=crop_size,
            )

            ys, xs = np.where(vert_mask)
            x_min = int(xs.min()) if len(xs) else 0
            y_min = int(ys.min()) if len(ys) else 0
            x_max = int(xs.max()) if len(xs) else 0
            y_max = int(ys.max()) if len(ys) else 0

            rec: Dict[str, Any] = {
                "patient_id": pid,
                "view": view_name.upper(),
                "image": img_name,
                "level": f"L{k}",
                "skip": skip_flag,
                "status": status_str,
                "grabcut_converged": gc_stats["grabcut_converged"],
                "iou_with_prior": gc_stats["iou_with_prior"],
                "area_px": gc_stats["area_px"],
                "x_min": x_min,
                "y_min": y_min,
                "x_max": x_max,
                "y_max": y_max,
                "TL_x": round(float(rect_box[0, 0]), 1),
                "TL_y": round(float(rect_box[0, 1]), 1),
                "TR_x": round(float(rect_box[1, 0]), 1),
                "TR_y": round(float(rect_box[1, 1]), 1),
                "BR_x": round(float(rect_box[2, 0]), 1),
                "BR_y": round(float(rect_box[2, 1]), 1),
                "BL_x": round(float(rect_box[3, 0]), 1),
                "BL_y": round(float(rect_box[3, 1]), 1),
                "crop_path": str(crop_raw_path.resolve()),
                "crop_masked_path": str(crop_masked_path.resolve()),
            }
            view_records.append(rec)

            json_shapes.append(
                {
                    "label": f"L{k}",
                    "points": [[round(float(px), 1), round(float(py), 1)] for px, py in poly_pts],
                    "shape_type": "polygon",
                    "flags": {
                        "skip": bool(skip_flag),
                        "status": status_str,
                        "iou_with_prior": gc_stats["iou_with_prior"],
                    },
                }
            )

        overlay = cv2.addWeighted(tint_layer, 0.32, overlay, 0.68, 0)
        thickness = max(2, int(round(h / 900)))
        font_scale = max(0.55, h / 2200.0)
        for s in json_shapes:
            pts_i32 = np.round(np.asarray(s["points"], dtype=np.float32)).astype(np.int32)
            is_sk = s["flags"]["skip"]
            c = SKIP_COLOR if is_sk else CLEAN_COLOR
            cv2.polylines(overlay, [pts_i32], True, c, thickness)
            tx, ty = int(pts_i32[:, 0].min()), max(22, int(pts_i32[:, 1].min()) - 6)
            lbl_txt = f"{s['label']} {'SKIP' if is_sk else 'CLEAN'}"
            cv2.putText(overlay, lbl_txt, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, font_scale, c, thickness, cv2.LINE_AA)

        cv2.imwrite(str(masks_dir / f"{stem}_grabcut_labels.png"), label_map)
        cv2.imwrite(str(overlays_dir / f"{stem}_grabcut_overlay.png"), overlay)
        with open(json_dir / f"{stem}_grabcut.json", "w", encoding="utf-8") as f:
            json.dump(
                {
                    "version": "5.2.1",
                    "imagePath": img_name,
                    "imageHeight": h,
                    "imageWidth": w,
                    "shapes": json_shapes,
                },
                f,
                indent=1,
            )

        if idx % 100 == 0 or idx == len(image_names):
            print(f"    [{view_name}] GrabCut segmented {idx}/{len(image_names)} images", flush=True)

    out_csv = gc_root / "grabcut_segmentation_coords.csv"
    if view_records:
        with open(out_csv, "w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(view_records[0].keys()))
            writer.writeheader()
            writer.writerows(view_records)

    return view_records


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Picture-Based Vertebra Localization & Segmentation via GrabCut on AP and LAT."
    )
    parser.add_argument(
        "--inferenced-root",
        type=str,
        default=str(REMOTE_BASE_DIR / "Inferenced_LUMOS"),
        help="Path to Inferenced_LUMOS directory (default: /nas_hcfc/debanshu001/Loc_LUMOS/Inferenced_LUMOS).",
    )
    parser.add_argument("--crop-size", type=int, default=224, help="Per-vertebra output crop resolution (default: 224).")
    parser.add_argument("--grabcut-iters", type=int, default=5, help="GrabCut iterations per vertebra (default: 5).")
    parser.add_argument("--max-images", type=int, default=None, help="Optional cap on images per view for testing.")
    args = parser.parse_args()

    t0 = time.time()
    inf_root = Path(args.inferenced_root).resolve()
    manifest_csv = inf_root / "patient_level_skip_manifest.csv"

    combined_skip_lookup: Dict[Tuple[str, str], Dict[str, Any]] = {}
    if manifest_csv.is_file():
        with open(manifest_csv, "r", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                combined_skip_lookup[(r["patient_id"], r["level"])] = r

    print("=" * 84)
    print("STAGE 3: PICTURE-BASED VERTEBRA SEGMENTATION VIA GRABCUT (AP & LAT)")
    print(f"  Inferenced Root : {inf_root}")
    print(f"  Crop Size       : {args.crop_size}x{args.crop_size} | GrabCut Iters: {args.grabcut_iters}")
    print("=" * 84)

    ap_recs = process_view_grabcut(
        inferenced_root=inf_root,
        view_name="AP",
        combined_skip_lookup=combined_skip_lookup,
        crop_size=args.crop_size,
        gc_iters=args.grabcut_iters,
        max_images=args.max_images,
    )
    lat_recs = process_view_grabcut(
        inferenced_root=inf_root,
        view_name="LAT",
        combined_skip_lookup=combined_skip_lookup,
        crop_size=args.crop_size,
        gc_iters=args.grabcut_iters,
        max_images=args.max_images,
    )

    all_recs = ap_recs + lat_recs
    clean_recs = [r for r in all_recs if int(r["skip"]) == 0]
    skip_recs = [r for r in all_recs if int(r["skip"]) == 1]

    clean_dataset_csv = inf_root / "grabcut_clean_vertebrae_dataset.csv"
    all_dataset_csv = inf_root / "grabcut_all_vertebrae_dataset.csv"
    if all_recs:
        fieldnames = list(all_recs[0].keys())
        with open(all_dataset_csv, "w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fieldnames)
            w.writeheader()
            w.writerows(all_recs)
        with open(clean_dataset_csv, "w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fieldnames)
            w.writeheader()
            w.writerows(clean_recs)

    print("=" * 84)
    print(
        f"STAGE 3 GRABCUT COMPLETE in {time.time() - t0:.1f}s! "
        f"Total segmented vertebrae: {len(all_recs)} | Clean (skip=0): {len(clean_recs)} | Quarantined (skip=1): {len(skip_recs)}"
    )
    print(f"  Clean Vertebrae Dataset CSV : {clean_dataset_csv}")
    print("=" * 84)


if __name__ == "__main__":
    main()
