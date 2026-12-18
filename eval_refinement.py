#!/usr/bin/env python3
"""
Mask Refinement Evaluation & Paper Table Generator (`eval_refinement.py`).

Evaluates segmentation masks (`*_labels.png` or LabelMe `*.json` polygons) against
ground-truth masks/JSONs across L1-L4 using:
  - Dice Similarity Coefficient (DSC %)
  - IoU / Jaccard Index (%)
  - 95% Hausdorff Distance (HD95, px)
  - Average Symmetric Surface Distance (ASSD, px)
  - Boundary F1-Score (BF1 % at 3px tolerance)
  - Precision (%) & Recall (%)

Also supports multi-method ablation comparison (e.g., Raw Quad Prior vs. Snapped Quad
vs. OpenCV GrabCut vs. Shape-Prior Radiographic GrabCut) and writes publication-ready
CSV & JSON tables.

Usage:
  python eval_refinement.py \
      --pred-dir /nas_hcfc/debanshu001/Loc_LUMOS/Inferenced_LUMOS/LAT/radiographic_grabcut/masks \
      --gt-dir   /nas_hcfc/debanshu001/Loc_LUMOS/Inferenced_LUMOS/LAT/implant_screen/masks \
      --out      /nas_hcfc/debanshu001/Loc_LUMOS/Inferenced_LUMOS/LAT/eval_refinement
"""

import argparse
import csv
import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
from scipy import ndimage

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from configs.default_config import REMOTE_BASE_DIR


LEVELS = (1, 2, 3, 4)


def _extract_stem(path: Path) -> str:
    name = path.stem
    for suffix in ("_grabcut_labels", "_labels", "_v6", "_rgc"):
        if name.endswith(suffix):
            return name[: -len(suffix)]
    return name


def load_label_map_from_file(path: Path, shape_hint: Optional[Tuple[int, int]] = None) -> Optional[np.ndarray]:
    """Load an integer label map (0=bg, 1..4=L1..L4) from either a PNG mask or LabelMe JSON."""
    if path.suffix.lower() == ".png":
        m = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
        if m is None:
            return None
        if m.ndim == 3:
            m = m[..., 0]
        return m.astype(np.uint8)

    if path.suffix.lower() == ".json":
        d = json.loads(path.read_text(encoding="utf-8"))
        h = int(d.get("imageHeight") or (shape_hint[0] if shape_hint else 0))
        w = int(d.get("imageWidth") or (shape_hint[1] if shape_hint else 0))
        if h <= 0 or w <= 0:
            return None
        lab = np.zeros((h, w), dtype=np.uint8)
        for s in d.get("shapes", []):
            lbl = str(s.get("label", ""))
            m = re.match(r"^L([1-4])$", lbl.strip())
            if m and s.get("points") and len(s["points"]) >= 3:
                k = int(m.group(1))
                pts = np.round(np.asarray(s["points"], dtype=np.float32)).astype(np.int32)
                tmp = np.zeros((h, w), dtype=np.uint8)
                cv2.fillPoly(tmp, [pts], 1)
                lab[tmp > 0] = k
        return lab
    return None


def discover_label_files(folder: Path) -> Dict[str, Path]:
    files: Dict[str, Path] = {}
    for ext in ("*_grabcut_labels.png", "*_labels.png", "*.json"):
        for p in sorted(folder.glob(ext)):
            stem = _extract_stem(p)
            if stem not in files:
                files[stem] = p
    return files


def surface_distances(pred_mask: np.ndarray, gt_mask: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Compute surface-to-surface distances between binary masks."""
    p = pred_mask > 0
    g = gt_mask > 0
    p_bdy = p ^ ndimage.binary_erosion(p)
    g_bdy = g ^ ndimage.binary_erosion(g)
    if not np.any(p_bdy) or not np.any(g_bdy):
        return np.array([0.0]), np.array([0.0])

    dt_g = ndimage.distance_transform_edt(~g_bdy)
    dt_p = ndimage.distance_transform_edt(~p_bdy)
    d_pg = dt_g[p_bdy]
    d_gp = dt_p[g_bdy]
    return d_pg, d_gp


def compute_mask_metrics(pred_mask: np.ndarray, gt_mask: np.ndarray, bf_tol_px: float = 3.0) -> Dict[str, float]:
    p = pred_mask > 0
    g = gt_mask > 0
    tp = int(np.sum(p & g))
    fp = int(np.sum(p & (~g)))
    fn = int(np.sum((~p) & g))

    if tp + fp + fn == 0:
        return {"dsc": 100.0, "iou": 100.0, "precision": 100.0, "recall": 100.0, "hd95": 0.0, "assd": 0.0, "bf1": 100.0}

    dsc = (2.0 * tp) / max(2.0 * tp + fp + fn, 1.0)
    iou = float(tp) / max(float(tp + fp + fn), 1.0)
    prec = float(tp) / max(float(tp + fp), 1.0)
    rec = float(tp) / max(float(tp + fn), 1.0)

    d_pg, d_gp = surface_distances(p, g)
    all_d = np.concatenate([d_pg, d_gp])
    hd95 = float(np.percentile(all_d, 95))
    assd = float(np.mean(all_d))

    bf_prec = float(np.mean(d_pg <= bf_tol_px))
    bf_rec = float(np.mean(d_gp <= bf_tol_px))
    bf1 = (2.0 * bf_prec * bf_rec) / max(bf_prec + bf_rec, 1e-8)

    return {
        "dsc": round(dsc * 100.0, 2),
        "iou": round(iou * 100.0, 2),
        "precision": round(prec * 100.0, 2),
        "recall": round(rec * 100.0, 2),
        "hd95": round(hd95, 2),
        "assd": round(assd, 2),
        "bf1": round(bf1 * 100.0, 2),
    }


def evaluate_method(method_name: str, pred_dir: Path, gt_files: Dict[str, Path]) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    pred_files = discover_label_files(pred_dir)
    common = sorted(set(pred_files.keys()) & set(gt_files.keys()))
    per_sample_rows: List[Dict[str, Any]] = []

    for stem in common:
        gt_lab = load_label_map_from_file(gt_files[stem])
        if gt_lab is None:
            continue
        pr_lab = load_label_map_from_file(pred_files[stem], shape_hint=gt_lab.shape)
        if pr_lab is None:
            continue
        if pr_lab.shape != gt_lab.shape:
            pr_lab = cv2.resize(pr_lab, (gt_lab.shape[1], gt_lab.shape[0]), interpolation=cv2.INTER_NEAREST)

        for k in LEVELS:
            gm = gt_lab == k
            pm = pr_lab == k
            if not np.any(gm):
                continue
            m = compute_mask_metrics(pm, gm)
            per_sample_rows.append({"method": method_name, "image": stem, "level": f"L{k}", **m})

    summary: Dict[str, Any] = {"method": method_name, "num_compartments": len(per_sample_rows)}
    for metric_key in ("dsc", "iou", "hd95", "assd", "bf1", "precision", "recall"):
        vals = [r[metric_key] for r in per_sample_rows]
        summary[f"{metric_key}_mean"] = round(float(np.mean(vals)), 2) if vals else 0.0
        summary[f"{metric_key}_std"] = round(float(np.std(vals)), 2) if vals else 0.0
    return per_sample_rows, summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate segmentation mask refinement & generate paper ablation tables.")
    parser.add_argument("--gt-dir", type=str, required=True, help="Directory of ground-truth masks (*_labels.png) or JSONs.")
    parser.add_argument(
        "--pred-dir",
        type=str,
        action="append",
        required=True,
        help="Prediction directory (or NAME=DIR, e.g. RadiographicGrabCut=/path/to/masks). Can pass multiple times for ablations.",
    )
    parser.add_argument(
        "--out",
        type=str,
        default=str(REMOTE_BASE_DIR / "Inferenced_LUMOS" / "eval_refinement"),
        help="Output directory for CSV/JSON tables.",
    )
    args = parser.parse_args()

    gt_dir = Path(args.gt_dir).resolve()
    out_dir = Path(args.out).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    gt_files = discover_label_files(gt_dir)
    if not gt_files:
        raise RuntimeError(f"No ground-truth label masks or JSONs found in {gt_dir}")

    all_rows: List[Dict[str, Any]] = []
    summaries: List[Dict[str, Any]] = []

    for spec in args.pred_dir:
        if "=" in spec:
            m_name, p_str = spec.split("=", 1)
        else:
            p_str = spec
            m_name = Path(p_str).parent.name
        p_dir = Path(p_str).resolve()
        rows, summ = evaluate_method(m_name, p_dir, gt_files)
        all_rows.extend(rows)
        summaries.append(summ)

    if all_rows:
        with open(out_dir / "refinement_per_level_metrics.csv", "w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()))
            w.writeheader()
            w.writerows(all_rows)

    if summaries:
        with open(out_dir / "refinement_ablation_table.csv", "w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(summaries[0].keys()))
            w.writeheader()
            w.writerows(summaries)

    with open(out_dir / "refinement_eval_report.json", "w", encoding="utf-8") as f:
        json.dump({"gt_dir": str(gt_dir), "summary": summaries}, f, indent=2)

    print("\n" + "=" * 96)
    print(f"{'Method':<26} | {'N':<5} | {'DSC (%)':<13} | {'IoU (%)':<13} | {'HD95 (px)':<11} | {'ASSD (px)':<11} | {'BF1 (%)'}")
    print("-" * 96)
    for s in summaries:
        print(
            f"{s['method']:<26} | {s['num_compartments']:<5} | "
            f"{s['dsc_mean']:>5.2f} ± {s['dsc_std']:<5.2f} | "
            f"{s['iou_mean']:>5.2f} ± {s['iou_std']:<5.2f} | "
            f"{s['hd95_mean']:>4.2f} ± {s['hd95_std']:<4.2f} | "
            f"{s['assd_mean']:>4.2f} ± {s['assd_std']:<4.2f} | "
            f"{s['bf1_mean']:>5.2f}%"
        )
    print("=" * 96)
    print(f"Saved tables to: {out_dir}")


if __name__ == "__main__":
    main()
