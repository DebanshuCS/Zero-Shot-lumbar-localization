#!/usr/bin/env python3
"""
Eq. (4): Shape-Prior Radiographic GrabCut (Stage 4).

Consumes `skip == 0` vertebra polygons from `boxes_v6.csv` (and `json/`),
masks out hardware/cement regions (`*_hardware.png`), and minimizes the
Shape-Prior Radiographic GrabCut energy:

  E(L) = sum_p [ D_app(p, L_p) + lambda_shape * D_shape(p, L_p) ]
       + sum_{(p,q) in N_8} V_pq(L_p, L_q)

where:
  - D_app   : Gaussian Mixture Model (sklearn.mixture.GaussianMixture) negative
              log-likelihood on [CLAHE_intensity, Bilateral_intensity, Edge_map]
  - D_shape : Signed Euclidean distance prior (scipy.ndimage.distance_transform_edt)
              from the `skip == 0` vertebra polygon boundary
  - V_pq    : Contrast-sensitive 8-neighbor Potts boundary smoothness term
  - Solver  : Exact s-t Min-Cut / Max-Flow via PyMaxflow (`maxflow.Graph`), with
              automatic fallback if PyMaxflow or scikit-learn is unavailable.

Usage:
  python radiographic_grabcut.py \
      --images /nas_hcfc/debanshu001/Loc_LUMOS/Inferenced_LUMOS/LAT/images \
      --boxes  /nas_hcfc/debanshu001/Loc_LUMOS/Inferenced_LUMOS/LAT/implant_screen/boxes_v6.csv \
      --json-dir /nas_hcfc/debanshu001/Loc_LUMOS/Inferenced_LUMOS/LAT/implant_screen/json \
      --hw-dir /nas_hcfc/debanshu001/Loc_LUMOS/Inferenced_LUMOS/LAT/implant_screen/masks \
      --out /nas_hcfc/debanshu001/Loc_LUMOS/Inferenced_LUMOS/LAT/radiographic_grabcut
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
from scipy import ndimage

try:
    import maxflow
    HAS_MAXFLOW = True
except ImportError:
    HAS_MAXFLOW = False

try:
    from sklearn.mixture import GaussianMixture
    HAS_SKLEARN = True
except ImportError:
    HAS_SKLEARN = False

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from configs.default_config import REMOTE_BASE_DIR
from implant_screen_v6 import order_corners, poly_mask


LEVELS = (1, 2, 3, 4)
CLEAN_COLOR = (0, 220, 0)


class _FallbackGMM:
    """Minimal diagonal GMM fallback if scikit-learn is not installed."""

    def __init__(self, n_components: int = 3) -> None:
        self.k = max(1, int(n_components))
        self.means: Optional[np.ndarray] = None
        self.vars: Optional[np.ndarray] = None
        self.weights: Optional[np.ndarray] = None

    def fit(self, X: np.ndarray) -> "_FallbackGMM":
        # Quantile-based initialization + 4 EM steps
        qs = np.linspace(10, 90, self.k)
        pivots = np.percentile(X[:, 0], qs)
        assign = np.argmin(np.abs(X[:, 0:1] - pivots[None, :]), axis=1)
        d = X.shape[1]
        self.means = np.zeros((self.k, d), dtype=np.float64)
        self.vars = np.ones((self.k, d), dtype=np.float64)
        self.weights = np.full(self.k, 1.0 / self.k, dtype=np.float64)
        for c in range(self.k):
            pts = X[assign == c]
            if len(pts) >= 5:
                self.means[c] = pts.mean(axis=0)
                self.vars[c] = pts.var(axis=0) + 1e-3
                self.weights[c] = float(len(pts)) / float(len(X))
            else:
                self.means[c] = X.mean(axis=0)
                self.vars[c] = X.var(axis=0) + 1e-3
        return self

    def score_samples(self, X: np.ndarray) -> np.ndarray:
        assert self.means is not None and self.vars is not None and self.weights is not None
        log_probs = []
        for c in range(self.k):
            diff = X - self.means[c]
            lp = -0.5 * np.sum(np.log(2.0 * np.pi * self.vars[c]) + (diff ** 2) / self.vars[c], axis=1)
            log_probs.append(np.log(max(self.weights[c], 1e-6)) + lp)
        stacked = np.stack(log_probs, axis=1)
        m = np.max(stacked, axis=1, keepdims=True)
        return (m[:, 0] + np.log(np.sum(np.exp(stacked - m), axis=1)))


def extract_radiographic_features(gray_crop: np.ndarray) -> np.ndarray:
    """Build 3-channel feature tensor (H, W, 3): [CLAHE, Bilateral, Sobel Edge]."""
    clahe = cv2.createCLAHE(clipLimit=2.2, tileGridSize=(4, 4)).apply(gray_crop)
    bilat = cv2.bilateralFilter(clahe, d=7, sigmaColor=35, sigmaSpace=35)
    gx = cv2.Sobel(bilat.astype(np.float32), cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(bilat.astype(np.float32), cv2.CV_32F, 0, 1, ksize=3)
    grad = np.hypot(gx, gy)
    g_scale = float(np.percentile(grad, 98)) + 1e-5
    grad_u8 = np.clip((grad / g_scale) * 255.0, 0.0, 255.0).astype(np.uint8)
    feats = np.stack([clahe, bilat, grad_u8], axis=-1).astype(np.float64) / 255.0
    return feats


def compute_signed_shape_prior(poly_mask_local: np.ndarray, sigma_shape: float) -> Tuple[np.ndarray, np.ndarray]:
    """Compute signed distance transform phi(p) and soft foreground/background shape costs."""
    fg_bool = poly_mask_local > 0
    d_in = ndimage.distance_transform_edt(fg_bool)
    d_out = ndimage.distance_transform_edt(~fg_bool)
    # phi > 0 inside polygon, phi < 0 outside polygon
    phi = d_in - d_out
    prob_fg = 1.0 / (1.0 + np.exp(-phi / max(sigma_shape, 1.0)))
    prob_fg = np.clip(prob_fg, 1e-4, 1.0 - 1e-4)
    d_shape_fg = -np.log(prob_fg)
    d_shape_bg = -np.log(1.0 - prob_fg)
    return d_shape_fg, d_shape_bg


def _fit_gmm(samples: np.ndarray, n_components: int = 3, seed: int = 0) -> Any:
    if len(samples) < max(20, n_components * 4):
        return _FallbackGMM(n_components=1).fit(samples if len(samples) > 0 else np.zeros((10, 3)))
    if HAS_SKLEARN:
        gmm = GaussianMixture(
            n_components=n_components,
            covariance_type="diag",
            max_iter=40,
            reg_covar=1e-4,
            random_state=seed,
        )
        gmm.fit(samples)
        return gmm
    return _FallbackGMM(n_components=n_components).fit(samples)


def solve_graph_cut_maxflow(
    u_fg: np.ndarray,
    u_bg: np.ndarray,
    gray_norm: np.ndarray,
    gamma: float = 12.0,
) -> np.ndarray:
    """Solve exact 8-neighbor binary Graph-Cut (Eq. 4) using PyMaxflow."""
    h, w = u_fg.shape
    # Compute contrast sensitivity beta = 1 / (2 * mean(||Ip - Iq||^2))
    diffs_sq = []
    for dy, dx in ((0, 1), (1, 0), (1, 1), (1, -1)):
        y0, y1 = max(0, -dy), min(h, h - dy)
        x0, x1 = max(0, -dx), min(w, w - dx)
        d = gray_norm[y0:y1, x0:x1] - gray_norm[y0 + dy : y1 + dy, x0 + dx : x1 + dx]
        diffs_sq.append(float(np.mean(d ** 2)))
    mean_d2 = max(float(np.mean(diffs_sq)), 1e-5)
    beta = 1.0 / (2.0 * mean_d2)

    if HAS_MAXFLOW:
        g = maxflow.Graph[float](h * w, 4 * h * w)
        nodeids = g.add_grid_nodes((h, w))
        g.add_grid_tedges(nodeids, u_fg, u_bg)

        for dy, dx in ((0, 1), (1, 0), (1, 1), (1, -1)):
            dist = math.sqrt(dy * dy + dx * dx) if (dy != 0 and dx != 0) else 1.0
            y0, y1 = max(0, -dy), min(h, h - dy)
            x0, x1 = max(0, -dx), min(w, w - dx)
            d = gray_norm[y0:y1, x0:x1] - gray_norm[y0 + dy : y1 + dy, x0 + dx : x1 + dx]
            w_pq = (gamma / dist) * np.exp(-beta * (d ** 2))
            n1 = nodeids[y0:y1, x0:x1]
            n2 = nodeids[y0 + dy : y1 + dy, x0 + dx : x1 + dx]
            for a_id, b_id, w_val in zip(n1.ravel(), n2.ravel(), w_pq.ravel()):
                g.add_edge(int(a_id), int(b_id), float(w_val), float(w_val))

        g.maxflow()
        # PyMaxflow convention: get_grid_segments(nodeids) is True where node belongs to SINK (source=0)
        # With add_grid_tedges(nodeids, u_fg, u_bg), cap_source=u_fg, cap_sink=u_bg:
        # nodes cut from source (in sink segment) pay u_fg -> wait: if segment==1 means SINK,
        # let's pick label minimizing unary cost on average:
        seg = g.get_grid_segments(nodeids)
        fg_mask = ~seg
        # Sanity orientation check against unary preference
        cost_keep = float(np.sum(np.where(fg_mask, u_fg, u_bg)))
        cost_flip = float(np.sum(np.where(seg, u_fg, u_bg)))
        return fg_mask if cost_keep <= cost_flip else seg

    # Iterative MRF / ICM fallback when PyMaxflow is not installed
    fg = u_fg <= u_bg
    for _ in range(6):
        nbr_fg_weight = np.zeros((h, w), dtype=np.float64)
        nbr_bg_weight = np.zeros((h, w), dtype=np.float64)
        for dy, dx in ((0, 1), (1, 0), (1, 1), (1, -1), (0, -1), (-1, 0), (-1, -1), (-1, 1)):
            dist = 1.4142 if (dy != 0 and dx != 0) else 1.0
            y0, y1 = max(0, -dy), min(h, h - dy)
            x0, x1 = max(0, -dx), min(w, w - dx)
            d = gray_norm[y0:y1, x0:x1] - gray_norm[y0 + dy : y1 + dy, x0 + dx : x1 + dx]
            w_pq = (gamma / dist) * np.exp(-beta * (d ** 2))
            other_fg = fg[y0 + dy : y1 + dy, x0 + dx : x1 + dx]
            nbr_fg_weight[y0:y1, x0:x1] += np.where(~other_fg, w_pq, 0.0)
            nbr_bg_weight[y0:y1, x0:x1] += np.where(other_fg, w_pq, 0.0)
        fg = (u_fg + nbr_fg_weight) <= (u_bg + nbr_bg_weight)
    return fg


import math  # ensure math is available for solve_graph_cut_maxflow


def run_shape_prior_radiographic_grabcut(
    gray_full: np.ndarray,
    poly_full: np.ndarray,
    hw_mask_full: Optional[np.ndarray] = None,
    lambda_shape: float = 1.25,
    gamma: float = 8.0,
    n_iters: int = 4,
    gmm_components: int = 3,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Dict[str, Any]]:
    """Run Eq. (4) Shape-Prior Radiographic GrabCut on a single vertebra ROI."""
    h, w = gray_full.shape
    quad = order_corners(poly_full)
    prior_full = poly_mask((h, w), quad)
    prior_area = max(int(prior_full.sum()), 1)

    x_min_q, y_min_q = quad.min(axis=0)
    x_max_q, y_max_q = quad.max(axis=0)
    qw = max(float(x_max_q - x_min_q), 16.0)
    qh = max(float(y_max_q - y_min_q), 16.0)
    pad_x, pad_y = int(round(0.42 * qw)), int(round(0.42 * qh))

    x0 = max(0, int(np.floor(x_min_q)) - pad_x)
    y0 = max(0, int(np.floor(y_min_q)) - pad_y)
    x1 = min(w, int(np.ceil(x_max_q)) + pad_x)
    y1 = min(h, int(np.ceil(y_max_q)) + pad_y)

    crop_g = gray_full[y0:y1, x0:x1]
    ch, cw = crop_g.shape
    quad_local = quad - np.array([x0, y0], dtype=np.float32)
    prior_local = poly_mask((ch, cw), quad_local)

    feats = extract_radiographic_features(crop_g)
    gray_norm = feats[:, :, 1]
    X_all = feats.reshape(-1, 3)

    sigma_shape = max(4.0, 0.14 * min(qw, qh))
    d_shape_fg, d_shape_bg = compute_signed_shape_prior(prior_local, sigma_shape=sigma_shape)

    # Definite background outside dilated outer band + hardware pixels
    k_dil = max(5, int(round(0.25 * min(qw, qh))) | 1)
    k_ero = max(5, int(round(0.28 * min(qw, qh))) | 1)
    el_dil = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_dil, k_dil))
    el_ero = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_ero, k_ero))

    outer_band = cv2.dilate(prior_local.astype(np.uint8), el_dil) > 0
    definite_bg = ~outer_band
    definite_fg = cv2.erode(prior_local.astype(np.uint8), el_ero) > 0

    if hw_mask_full is not None:
        hw_local = hw_mask_full[y0:y1, x0:x1] > 0
        if np.any(hw_local) and np.mean(hw_local[prior_local]) < 0.70:
            definite_bg = definite_bg | hw_local
            definite_fg = definite_fg & (~hw_local)

    fg_mask = prior_local.copy()
    for _ in range(max(1, int(n_iters))):
        fg_samples = feats[fg_mask]
        bg_samples = feats[~fg_mask]
        if len(fg_samples) > 4000:
            fg_samples = fg_samples[:: max(1, len(fg_samples) // 4000)]
        if len(bg_samples) > 4000:
            bg_samples = bg_samples[:: max(1, len(bg_samples) // 4000)]

        gmm_fg = _fit_gmm(fg_samples, n_components=gmm_components)
        gmm_bg = _fit_gmm(bg_samples, n_components=gmm_components)

        d_app_fg = -gmm_fg.score_samples(X_all).reshape(ch, cw)
        d_app_bg = -gmm_bg.score_samples(X_all).reshape(ch, cw)

        u_fg = d_app_fg + lambda_shape * d_shape_fg
        u_bg = d_app_bg + lambda_shape * d_shape_bg

        # Enforce hard trimap constraints
        u_fg[definite_bg] = 1e6
        u_bg[definite_bg] = 0.0
        u_bg[definite_fg] = 1e6
        u_fg[definite_fg] = 0.0

        fg_mask = solve_graph_cut_maxflow(u_fg, u_bg, gray_norm, gamma=gamma)

    # Morphological cleanup + largest component overlapping prior
    fg_u8 = fg_mask.astype(np.uint8)
    k_close = max(5, int(round(0.08 * min(qw, qh))) | 1)
    fg_u8 = cv2.morphologyEx(
        fg_u8, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_close, k_close))
    )
    n_cc, lab_cc, _, _ = cv2.connectedComponentsWithStats(fg_u8)
    best_cc, best_ov = 0, 0
    for c_i in range(1, n_cc):
        ov = int(np.sum((lab_cc == c_i) & prior_local))
        if ov > best_ov:
            best_ov = ov
            best_cc = c_i
    if best_cc > 0:
        fg_u8 = (lab_cc == best_cc).astype(np.uint8)
        cnts = cv2.findContours(fg_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[-2]
        if cnts:
            filled = np.zeros_like(fg_u8)
            cv2.drawContours(filled, [max(cnts, key=cv2.contourArea)], -1, 1, thickness=-1)
            fg_u8 = filled

    area_ratio = float(fg_u8.sum()) / float(prior_area)
    converged = 0.45 <= area_ratio <= 1.55
    if not converged:
        fg_u8 = prior_local.astype(np.uint8)

    full_mask = np.zeros((h, w), dtype=bool)
    full_mask[y0:y1, x0:x1] = fg_u8 > 0

    cnts = cv2.findContours(fg_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[-2]
    if cnts:
        main_cnt = max(cnts, key=cv2.contourArea)
        eps = 0.005 * cv2.arcLength(main_cnt, True)
        poly_out = cv2.approxPolyDP(main_cnt, eps, True).reshape(-1, 2).astype(np.float32)
        poly_out += np.array([x0, y0], dtype=np.float32)
        rect_box = order_corners(
            cv2.boxPoints(cv2.minAreaRect(main_cnt)) + np.array([x0, y0], dtype=np.float32)
        )
    else:
        poly_out = quad.copy()
        rect_box = quad.copy()

    inter = int((full_mask & prior_full).sum())
    union = max(int((full_mask | prior_full).sum()), 1)
    return (
        full_mask,
        poly_out,
        rect_box,
        {
            "solver": "PyMaxflow" if HAS_MAXFLOW else "MRF-ICM",
            "gmm": "sklearn" if HAS_SKLEARN else "numpy-em",
            "converged": int(converged),
            "iou_with_prior": round(float(inter) / float(union), 4),
            "area_px": int(full_mask.sum()),
        },
    )


def load_v6_clean_polygons(boxes_csv: Path, json_dir: Optional[Path] = None) -> Dict[str, Dict[int, np.ndarray]]:
    """Load only `skip == 0` vertebra polygons from `boxes_v6.csv` and optional `json/*_v6.json`."""
    clean_by_image: Dict[str, Dict[int, np.ndarray]] = {}
    with open(boxes_csv, "r", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if int(r.get("skip", 0) or 0) != 0:
                continue
            lvl_str = r.get("level", "")
            if not (lvl_str.startswith("L") and len(lvl_str) == 2 and lvl_str[1].isdigit()):
                continue
            k = int(lvl_str[1])
            img_name = r["image"]
            stem = Path(img_name).stem

            poly = None
            if json_dir is not None:
                jp = json_dir / f"{stem}_v6.json"
                if jp.is_file():
                    try:
                        data = json.loads(jp.read_text(encoding="utf-8"))
                        for s in data.get("shapes", []):
                            if s.get("label") == f"L{k}" and s.get("points"):
                                poly = np.asarray(s["points"], dtype=np.float32)
                                break
                    except Exception:
                        poly = None

            if poly is None and r.get("TL_x", "") != "":
                poly = np.array(
                    [
                        [float(r["TL_x"]), float(r["TL_y"])],
                        [float(r["TR_x"]), float(r["TR_y"])],
                        [float(r["BR_x"]), float(r["BR_y"])],
                        [float(r["BL_x"]), float(r["BL_y"])],
                    ],
                    dtype=np.float32,
                )
            if poly is not None and len(poly) >= 3:
                clean_by_image.setdefault(img_name, {})[k] = poly
    return clean_by_image


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Eq. (4): Shape-Prior Radiographic GrabCut consuming skip==0 polygons from boxes_v6.csv / json/."
    )
    parser.add_argument(
        "--images",
        type=str,
        default=str(REMOTE_BASE_DIR / "Inferenced_LUMOS" / "LAT" / "images"),
        help="Folder of input radiographs.",
    )
    parser.add_argument(
        "--boxes",
        type=str,
        default=str(REMOTE_BASE_DIR / "Inferenced_LUMOS" / "LAT" / "implant_screen" / "boxes_v6.csv"),
        help="Path to boxes_v6.csv from implant_screen_v6.py.",
    )
    parser.add_argument(
        "--json-dir",
        type=str,
        default=str(REMOTE_BASE_DIR / "Inferenced_LUMOS" / "LAT" / "implant_screen" / "json"),
        help="Optional folder of *_v6.json polygons.",
    )
    parser.add_argument(
        "--hw-dir",
        type=str,
        default=str(REMOTE_BASE_DIR / "Inferenced_LUMOS" / "LAT" / "implant_screen" / "masks"),
        help="Optional folder of *_hardware.png masks.",
    )
    parser.add_argument(
        "--out",
        type=str,
        default=str(REMOTE_BASE_DIR / "Inferenced_LUMOS" / "LAT" / "radiographic_grabcut"),
        help="Output folder for masks, overlays, crops, and CSV.",
    )
    parser.add_argument("--lambda-shape", type=float, default=1.25)
    parser.add_argument("--gamma", type=float, default=8.0)
    parser.add_argument("--n-iters", type=int, default=4)
    parser.add_argument("--crop-size", type=int, default=224)
    parser.add_argument("--max-images", type=int, default=None)
    args = parser.parse_args()

    t0 = time.time()
    img_dir = Path(args.images).resolve()
    boxes_csv = Path(args.boxes).resolve()
    json_dir = Path(args.json_dir).resolve() if args.json_dir and Path(args.json_dir).is_dir() else None
    hw_dir = Path(args.hw_dir).resolve() if args.hw_dir and Path(args.hw_dir).is_dir() else None
    out_dir = Path(args.out).resolve()

    for sub in ("masks", "overlays", "json", "crops_clean"):
        (out_dir / sub).mkdir(parents=True, exist_ok=True)

    clean_map = load_v6_clean_polygons(boxes_csv, json_dir=json_dir)
    image_names = sorted(clean_map.keys())
    if args.max_images is not None and args.max_images > 0:
        image_names = image_names[: args.max_images]

    print("=" * 84)
    print("EQ. (4): SHAPE-PRIOR RADIOGRAPHIC GRABCUT (STAGE 4)")
    print(f"  Images          : {img_dir} ({len(image_names)} images with skip==0 levels)")
    print(f"  Boxes CSV       : {boxes_csv}")
    print(f"  Backend         : GraphCut={'PyMaxflow' if HAS_MAXFLOW else 'MRF-ICM'} | GMM={'sklearn' if HAS_SKLEARN else 'NumPy-EM'}")
    print(f"  Output Dir      : {out_dir}")
    print("=" * 84)

    rows: List[Dict[str, Any]] = []
    for idx, img_name in enumerate(image_names, start=1):
        img_path = img_dir / img_name
        if not img_path.is_file():
            continue
        gray = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
        if gray is None:
            continue
        h, w = gray.shape
        stem = Path(img_name).stem
        hw_mask = None
        if hw_dir is not None and (hw_dir / f"{stem}_hardware.png").is_file():
            hw_mask = cv2.imread(str(hw_dir / f"{stem}_hardware.png"), cv2.IMREAD_GRAYSCALE)

        label_map = np.zeros((h, w), dtype=np.uint8)
        ov = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
        tint = ov.copy()
        shapes = []

        for k in sorted(clean_map[img_name].keys()):
            poly_prior = clean_map[img_name][k]
            mask_k, poly_k, box_k, stats = run_shape_prior_radiographic_grabcut(
                gray_full=gray,
                poly_full=poly_prior,
                hw_mask_full=hw_mask,
                lambda_shape=args.lambda_shape,
                gamma=args.gamma,
                n_iters=args.n_iters,
            )
            label_map[mask_k] = k
            tint[mask_k] = CLEAN_COLOR

            # Save 224x224 masked crop
            ys, xs = np.where(mask_k)
            if len(ys) > 10:
                y0, y1 = max(0, int(ys.min()) - 8), min(h, int(ys.max()) + 8)
                x0, x1 = max(0, int(xs.min()) - 8), min(w, int(xs.max()) + 8)
                roi_g = cv2.createCLAHE(2.0, (4, 4)).apply(gray[y0:y1, x0:x1])
                roi_m = mask_k[y0:y1, x0:x1].astype(np.float32)
                masked_roi = np.round(roi_g.astype(np.float32) * (0.12 + 0.88 * roi_m)).astype(np.uint8)
                crop_out = cv2.resize(masked_roi, (args.crop_size, args.crop_size), interpolation=cv2.INTER_AREA)
                cv2.imwrite(str(out_dir / "crops_clean" / f"{stem}_L{k}.png"), crop_out)

            shapes.append(
                {
                    "label": f"L{k}",
                    "points": [[round(float(px), 1), round(float(py), 1)] for px, py in poly_k],
                    "shape_type": "polygon",
                    "flags": {"skip": False, **stats},
                }
            )
            rows.append(
                {
                    "image": img_name,
                    "level": f"L{k}",
                    "skip": 0,
                    **stats,
                    "TL_x": round(float(box_k[0, 0]), 1),
                    "TL_y": round(float(box_k[0, 1]), 1),
                    "TR_x": round(float(box_k[1, 0]), 1),
                    "TR_y": round(float(box_k[1, 1]), 1),
                    "BR_x": round(float(box_k[2, 0]), 1),
                    "BR_y": round(float(box_k[2, 1]), 1),
                    "BL_x": round(float(box_k[3, 0]), 1),
                    "BL_y": round(float(box_k[3, 1]), 1),
                }
            )

        ov = cv2.addWeighted(tint, 0.30, ov, 0.70, 0)
        for s in shapes:
            pts_i32 = np.round(np.asarray(s["points"], dtype=np.float32)).astype(np.int32)
            cv2.polylines(ov, [pts_i32], True, CLEAN_COLOR, 2)
        cv2.imwrite(str(out_dir / "masks" / f"{stem}_labels.png"), label_map)
        cv2.imwrite(str(out_dir / "overlays" / f"{stem}_rgc.png"), ov)
        with open(out_dir / "json" / f"{stem}_rgc.json", "w", encoding="utf-8") as f:
            json.dump({"version": "5.2.1", "imagePath": img_name, "imageHeight": h, "imageWidth": w, "shapes": shapes}, f, indent=1)

        if idx % 100 == 0 or idx == len(image_names):
            print(f"  Processed [{idx}/{len(image_names)}] images", flush=True)

    out_csv = out_dir / "radiographic_grabcut_coords.csv"
    if rows:
        with open(out_csv, "w", encoding="utf-8", newline="") as f:
            w_csv = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w_csv.writeheader()
            w_csv.writerows(rows)

    print(f"Stage 4 complete in {time.time() - t0:.1f}s -> {out_csv}")


if __name__ == "__main__":
    main()
