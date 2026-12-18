#!/usr/bin/env python3
"""implant_screen_v6 - flag L1-L4 compartments that contain implants or bone cement (lateral & AP spine X-ray).

Self-contained (needs only numpy + opencv). Input images must already face the same way (anterior side
left) and have a landmark JSON per image (LabelMe points whose labels contain L1..L4, 4 corners each).

Pipeline
  1. Adaptive hardware detection. Candidates come from a white top-hat and a per-image brightness floor,
     then are filtered by shape: hardware is THICK and HOMOGENEOUS (screws, rods, nuts), saturated thin bars
     are accepted as cage markers, thin bright bone lines (endplates, osteophytes) are rejected. No absolute
     intensity threshold is required (metal is often not saturated in LUMOS exports).
  2. Compartment boxes. The landmark quad is a prior; its four edges are snapped to image edges. For images
     with hardware, boxes are borrowed from the most similar CLEAN images (affine registration on gradient
     images with hardware masked out), combined by per-corner median, and snapped again. A landmark box is
     kept when it agrees with the transferred box (IoU >= trust-iou), otherwise the transferred box is used.
     Optional: an external implant mask (--ext-hw-dir, e.g. from implant_ae.py) can be fused with it (--fuse or/and/ext).
  3. Max-area flagging. Every hardware component is assigned to the compartment where its overlap area is
     largest. A compartment is flagged `skip` when hardware occupies enough of its body or band, when it
     holds the dominant share of all hardware, when cage markers sit in an adjacent disc gap, or when it
     contains a compact cement mass. A continuous `hw_score` (>=1 flags, 0.5-1 = review) is reported.
  4. Outputs (images first, coordinates after): overlay PNG, label / skip / hardware masks, CSV and
     LabelMe-style JSON with coordinates, run_config.json for provenance.

  python implant_screen_v6.py run      --images DIR --landmarks DIR --out DIR
  python implant_screen_v6.py coords   --masks DIR/masks --out DIR/coords
  python implant_screen_v6.py validate --images DIR --landmarks DIR --out DIR --simulate-implant
  python implant_screen_v6.py evaluate --pred DIR/boxes_v6.csv --gt manual_flags.csv --out DIR
  python implant_screen_v6.py selftest
"""
import argparse
import csv
import hashlib
import json
import platform
import re
import sys
import tempfile
import time
from pathlib import Path

import cv2
import numpy as np

VERSION = "6.0"
LEVELS = (1, 2, 3, 4)
IMG_EXT = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}
RW, RH = 256, 512
COLORS = {"clean": (0, 200, 0), "metal": (0, 0, 255), "cement": (0, 140, 255), "uncertain": (0, 255, 255)}


class _CompatRNG:
    """Compatibility wrapper for Python 3.6 / older NumPy without np.random.default_rng."""

    def __init__(self, seed=0):
        if hasattr(np.random, "default_rng"):
            self._rng = np.random.default_rng(seed)
            self._modern = True
        else:
            self._rng = np.random.RandomState(seed)
            self._modern = False

    def integers(self, low, high=None, size=None):
        if self._modern:
            return self._rng.integers(low, high, size=size)
        return self._rng.randint(low, high, size=size)

    def uniform(self, low=0.0, high=1.0, size=None):
        return self._rng.uniform(low, high, size=size)

    def normal(self, loc=0.0, scale=1.0, size=None):
        return self._rng.normal(loc, scale, size=size)

    def choice(self, a, size=None, replace=True):
        return self._rng.choice(a, size=size, replace=replace)


# ============================================================================ basic helpers
def list_images(folder):
    return sorted(p for p in Path(folder).iterdir()
                  if p.suffix.lower() in IMG_EXT and not p.stem.endswith(("_overlay", "_v6")))


def read_gray(path):
    img = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if img is None:
        raise IOError(f"cannot read {path}")
    if img.ndim == 3:
        img = cv2.cvtColor(img[..., :3], cv2.COLOR_BGR2GRAY)
    if img.dtype != np.uint8:
        img = cv2.normalize(img.astype(np.float32), None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    return img


def order_corners(p):
    """Return the 4 points as TL, TR, BR, BL (sorted by angle around the centroid)."""
    p = np.asarray(p, np.float32)
    c = p.mean(0)
    return p[np.argsort(np.arctan2(p[:, 1] - c[1], p[:, 0] - c[0]))]


def load_landmarks(path):
    d = json.loads(Path(path).read_text())
    groups = {}
    for s in d.get("shapes", []):
        m = re.search(r"L\s*([1-4])", str(s.get("label", "")))
        if m and s.get("points"):
            groups.setdefault(int(m.group(1)), []).append(np.array(s["points"][0], np.float32))
    return {k: order_corners(np.stack(v)) for k, v in groups.items() if len(v) == 4}


def poly_mask(shape, poly):
    m = np.zeros(shape, np.uint8)
    cv2.fillPoly(m, [np.round(np.asarray(poly)).astype(np.int32)], 1)
    return m.astype(bool)


def quad_iou(shape, p, q):
    a, b = poly_mask(shape, p), poly_mask(shape, q)
    return float((a & b).sum() / max((a | b).sum(), 1))


def intersect(p1, d1, p2, d2):
    A = np.array([[d1[0], -d2[0]], [d1[1], -d2[1]]], np.float64)
    if abs(np.linalg.det(A)) < 1e-9:
        return None
    t = np.linalg.solve(A, np.asarray(p2, np.float64) - np.asarray(p1, np.float64))[0]
    return np.asarray(p1, np.float64) + t * np.asarray(d1, np.float64)


def ext_edge(P, Q, zl, zr):
    d = Q - P
    return P - zl * d, Q + zr * d


def band_polygon(q, zl, zr):
    a0, a1 = ext_edge(q[0], q[1], zl, zr)
    b0, b1 = ext_edge(q[3], q[2], zl, zr)
    return np.array([a0, a1, b1, b0])


def gap_polygon(q_up, q_dn, ge):
    e0, e1 = ext_edge(q_up[3], q_up[2], ge, ge)
    f0, f1 = ext_edge(q_dn[0], q_dn[1], ge, ge)
    return np.array([e0, e1, f1, f0])


def virtual_gap(q, side, ge, frac=0.35):
    height = 0.5 * (np.linalg.norm(q[3] - q[0]) + np.linalg.norm(q[2] - q[1]))
    if side == "top":
        e0, e1 = ext_edge(q[0], q[1], ge, ge)
        u = (q[1] - q[0]) / max(np.linalg.norm(q[1] - q[0]), 1e-6)
        s = frac * height * np.array([u[1], -u[0]])
        return np.array([e0 + s, e1 + s, e1, e0])
    e0, e1 = ext_edge(q[3], q[2], ge, ge)
    u = (q[2] - q[3]) / max(np.linalg.norm(q[2] - q[3]), 1e-6)
    s = frac * height * np.array([-u[1], u[0]])
    return np.array([e0, e1, e1 + s, e0 + s])


# ============================================================================ 1. hardware detection
def make_roi(shape, quad_sets):
    """Generous spine region: all quads, extended posteriorly (screws, rods) and slightly up/down."""
    h, w = shape
    allp = np.concatenate([np.asarray(q).reshape(-1, 2) for q in quad_sets])
    x0, y0 = allp.min(0)
    x1, y1 = allp.max(0)
    bw, bh = x1 - x0, y1 - y0
    roi = np.zeros(shape, bool)
    roi[int(max(0, y0 - 0.25 * bh)):int(min(h, y1 + 0.25 * bh)), int(max(0, x0 - 0.5 * bw)):int(min(w, x1 + 2.5 * bw))] = True
    return roi


def detect_hardware(g, roi, a):
    """Adaptive implant detection. Returns dict(lab, mask, mask_d, comps, T, floor).

    lab : int32 image, 0 = background, i = hardware component i (kept components only).
    comps : {i: dict(kind, area, thick, cv, aspect, sat)}.
    """
    h, w = g.shape
    size = max(h, w)
    empty = dict(lab=np.zeros(g.shape, np.int32), mask=np.zeros(g.shape, np.uint8), mask_d=np.zeros(g.shape, bool),
                 comps={}, T=0.0, floor=0.0)
    ys, xs = np.where(roi)
    if len(ys) == 0:
        return empty
    k = int(a.th_kernel * size) | 1
    Y0, Y1 = max(0, ys.min() - k), min(h, ys.max() + 1 + k)
    X0, X1 = max(0, xs.min() - k), min(w, xs.max() + 1 + k)
    gc = g[Y0:Y1, X0:X1]
    gs = cv2.GaussianBlur(gc, (0, 0), 1.5)
    th = cv2.morphologyEx(gs, cv2.MORPH_TOPHAT, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    body = gs >= 0.35 * np.percentile(g, 90)
    m = roi[Y0:Y1, X0:X1] & body
    if m.sum() < 1000:
        return empty
    T = max(a.th_min, a.th_frac * float(np.percentile(th[m], 99.9)))
    floor = float(np.percentile(gs[m], a.floor_pct))
    cand = ((th >= T) & (gs >= floor) & m).astype(np.uint8)
    cand = cv2.morphologyEx(cand, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(cand)
    dt = cv2.distanceTransform(cand, cv2.DIST_L2, 5)
    info = {}
    for i in range(1, n):
        area = int(st[i, cv2.CC_STAT_AREA])
        if area < max(30, a.min_cc_frac * h * w):
            continue
        mi = lab == i
        mdt = float(dt[mi].max())
        core = mi & (dt >= 0.5 * mdt)
        pts = cv2.findNonZero(mi.astype(np.uint8))
        (_, _), (rw, rh), _ = cv2.minAreaRect(pts)
        info[i] = dict(area=area, thick=mdt / size, cv=float(gs[core].std() / max(gs[core].mean(), 1)),
                       aspect=float(max(rw, rh) / max(min(rw, rh), 1.0)), sat=float((gc[mi] >= a.sat_thr).mean()), mask=mi)
    thick_union = np.zeros(cand.shape, np.uint8)
    for i, f in info.items():
        f["kind"] = "reject"
        if f["thick"] >= a.thick_min and f["cv"] <= a.core_cv_max:
            f["kind"] = "thick"
            thick_union[f["mask"]] = 1
    near = cv2.dilate(thick_union, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * int(a.sat_radius * size) + 1,) * 2)) > 0
    for i, f in info.items():
        if f["kind"] != "reject":
            continue
        if f["aspect"] >= a.bar_aspect and f["sat"] >= a.bar_sat:
            f["kind"] = "bar"                                # saturated thin bar: cage marker / wire
        elif (f["mask"] & near).any() and f["aspect"] >= 2.5:
            f["kind"] = "satellite"                          # rod or connector piece next to a screw
    full = np.zeros(g.shape, np.int32)
    comps, j = {}, 0
    for i, f in info.items():
        if f["kind"] == "reject":
            continue
        j += 1
        sub = np.zeros(g.shape, bool)
        sub[Y0:Y1, X0:X1] = f["mask"]
        full[sub & roi] = j
        comps[j] = {kk: vv for kk, vv in f.items() if kk != "mask"}
    mask = (full > 0).astype(np.uint8)
    mask_d = cv2.dilate(mask, np.ones((5, 5), np.uint8)).astype(bool)
    return dict(lab=full, mask=mask, mask_d=mask_d, comps=comps, T=T, floor=floor)


def hw_from_mask(g, mask, a):
    """Build the hardware dict (lab, mask, mask_d, comps) from any binary mask, e.g. an ARNAI-style autoencoder mask."""
    h, w = g.shape
    size = max(h, w)
    m = cv2.morphologyEx((mask > 0).astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, lab_, st, _ = cv2.connectedComponentsWithStats(m)
    dt = cv2.distanceTransform(m, cv2.DIST_L2, 5)
    full, comps, j = np.zeros(g.shape, np.int32), {}, 0
    for i in range(1, n):
        area = int(st[i, cv2.CC_STAT_AREA])
        if area < max(30, a.min_cc_frac * h * w):
            continue
        mi = lab_ == i
        mdt = float(dt[mi].max())
        core = mi & (dt >= 0.5 * mdt)
        (_, _), (rw, rh), _ = cv2.minAreaRect(cv2.findNonZero(mi.astype(np.uint8)))
        j += 1
        full[mi] = j
        comps[j] = dict(kind="thick", area=area, thick=mdt / size, cv=float(g[core].std() / max(g[core].mean(), 1)),
                        aspect=float(max(rw, rh) / max(min(rw, rh), 1.0)), sat=float((g[mi] >= a.sat_thr).mean()))
    mask_u = (full > 0).astype(np.uint8)
    return dict(lab=full, mask=mask_u, mask_d=cv2.dilate(mask_u, np.ones((5, 5), np.uint8)).astype(bool),
                comps=comps, T=0.0, floor=0.0)


def fuse_hardware(hw_rule, g, ext, roi, a):
    """Combine the rule detector with an external implant mask: rule (default), ext, or (union), and (agreement)."""
    if ext is None or a.fuse == "rule":
        return hw_rule
    ext = ext & roi
    if a.fuse == "ext":
        return hw_from_mask(g, ext, a)
    if a.fuse == "or":
        return hw_from_mask(g, ext | (hw_rule["mask"] > 0), a)
    keep = np.zeros(g.shape, np.uint8)                              # "and": keep rule components the external mask confirms
    for i in hw_rule["comps"]:
        mi = hw_rule["lab"] == i
        if ext[mi].mean() >= a.and_overlap:
            keep[mi] = 1
    return hw_from_mask(g, keep, a)


def load_ext_mask(a, stem, shape):
    if not a.ext_hw_dir:
        return None
    p = Path(a.ext_hw_dir) / f"{stem}_hardware.png"
    if not p.exists():
        return None
    m = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
    if m.shape != shape:
        m = cv2.resize(m, (shape[1], shape[0]), interpolation=cv2.INTER_NEAREST)
    return m > 0


# ============================================================================ 2. boxes (snapping, contour)
def grad_field(g, quads, hw_d, a):
    h, w = g.shape
    allp = np.concatenate(quads)
    pad = 0.35 * float((allp.max(0) - allp.min(0)).max())
    x0, y0 = int(max(0, allp[:, 0].min() - pad)), int(max(0, allp[:, 1].min() - pad))
    x1, y1 = int(min(w, allp[:, 0].max() + pad)), int(min(h, allp[:, 1].max() + pad))
    hv = float(np.median([0.5 * (np.linalg.norm(q[3] - q[0]) + np.linalg.norm(q[2] - q[1])) for q in quads]))
    sigma = float(np.clip(a.snap_sigma * hv, 1.5, 6.0))
    crop = cv2.createCLAHE(2.0, (4, 4)).apply(np.ascontiguousarray(g[y0:y1, x0:x1]))
    cs = cv2.GaussianBlur(crop.astype(np.float32), (0, 0), sigma)
    gx = cv2.Sobel(cs, cv2.CV_32F, 1, 0, ksize=3) / 8.0
    gy = cv2.Sobel(cs, cv2.CV_32F, 0, 1, ksize=3) / 8.0
    s = float(np.percentile(np.hypot(gx, gy), 95)) + 1e-6
    kk = int(2 * sigma + 3) | 1
    valid = 1.0 - cv2.dilate(hw_d[y0:y1, x0:x1].astype(np.uint8), np.ones((kk, kk), np.uint8)).astype(np.float32)
    return dict(gx=gx / s, gy=gy / s, valid=valid, off=(x0, y0))


def snap_quad(G, q, a):
    """Slide / tilt the four edges to the strongest outward bone->background edge. Returns (quad, conf)."""
    gx, gy, vd = G["gx"], G["gy"], G["valid"]
    ox, oy = G["off"]
    K = 40
    tt = np.linspace(-0.4, 0.4, K)
    cur = q.astype(np.float64).copy()
    conf = 0.0
    for _ in range(a.snap_iter):
        height = 0.5 * (np.linalg.norm(cur[3] - cur[0]) + np.linalg.norm(cur[2] - cur[1]))
        width = 0.5 * (np.linalg.norm(cur[1] - cur[0]) + np.linalg.norm(cur[2] - cur[3]))
        lines, confs = [], []
        for i in range(4):
            p, r = cur[i], cur[(i + 1) % 4]
            u = r - p
            L = np.linalg.norm(u)
            u = u / L
            n = np.array([u[1], -u[0]])
            m = (p + r) / 2
            rd = a.snap_Get_rd(height, width, i) if hasattr(a, "snap_Get_rd") else a.snap_range * (height if i in (0, 2) else width)
            ds = np.linspace(-rd, rd, a.snap_nd)[:, None]
            als = np.linspace(-a.snap_angle, a.snap_angle, a.snap_na)[None, :]
            ca, sa = np.cos(als), np.sin(als)
            ux, uy = ca * u[0] + sa * n[0], ca * u[1] + sa * n[1]
            nx, ny = ca * n[0] - sa * u[0], ca * n[1] - sa * u[1]
            px = (m[0] + ds * n[0])[..., None] + (tt * L)[None, None, :] * ux[..., None]
            py = (m[1] + ds * n[1])[..., None] + (tt * L)[None, None, :] * uy[..., None]
            mx = (px - ox).reshape(-1, K).astype(np.float32)
            my = (py - oy).reshape(-1, K).astype(np.float32)
            kw = dict(interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
            sgx, sgy, sv = cv2.remap(gx, mx, my, **kw), cv2.remap(gy, mx, my, **kw), cv2.remap(vd, mx, my, **kw)
            nxf = np.broadcast_to(nx[..., None], px.shape).reshape(-1, K)
            nyf = np.broadcast_to(ny[..., None], px.shape).reshape(-1, K)
            s = -(sgx * nxf + sgy * nyf) * sv
            score = s.sum(1) / np.maximum(sv.sum(1), 1e-3)
            pen = a.snap_lam * (ds / rd) ** 2 + a.snap_lam_ang * (als / a.snap_angle) ** 2
            total = score - np.broadcast_to(pen, (a.snap_nd, a.snap_na)).ravel()
            total[sv.mean(1) < 0.5] = -1e3
            b = int(np.argmax(total))
            if total[b] < -100:
                d, ang, sc = 0.0, 0.0, 0.0
            else:
                d, ang, sc = float(ds[b // a.snap_na, 0]), float(als[0, b % a.snap_na]), float(score[b])
            lines.append((m + d * n, np.cos(ang) * u + np.sin(ang) * n))
            confs.append(sc)
        new = []
        for i in range(4):
            c = intersect(*lines[(i - 1) % 4], *lines[i])
            new.append(cur[i] if c is None or np.linalg.norm(c - cur[i]) > 0.5 * max(height, width) else c)
        cur = np.array(new)
        conf = float(np.mean(confs))
    return cur.astype(np.float32), conf


def ray_radius(c, ang, poly):
    d = np.array([np.cos(ang), np.sin(ang)], np.float32)
    best = None
    for i in range(len(poly)):
        p, q = poly[i], poly[(i + 1) % len(poly)]
        e = q - p
        M = np.array([[d[0], -e[0]], [d[1], -e[1]]], np.float32)
        if abs(np.linalg.det(M)) < 1e-9:
            continue
        t, s = np.linalg.solve(M, p - c)
        if t > 0 and 0 <= s <= 1:
            best = t if best is None else min(best, t)
    return best


def polar_contour(g, poly, hw_d, a):
    """Optional tight outline (dynamic programming along rays) inside a narrow band around the box."""
    c = poly.mean(0).astype(np.float32)
    A, K = 72, 41
    th = np.linspace(0, 2 * np.pi, A, endpoint=False)
    R = np.array([ray_radius(c, t, poly) or np.nan for t in th], np.float32)
    if np.isnan(R).all():
        return None, 0.0
    R = np.where(np.isnan(R), np.nanmean(R), R)
    rel = np.linspace(1 - a.contour_band, 1 + a.contour_band, K, dtype=np.float32)
    rr = R[:, None] * rel[None, :]
    mx = (c[0] + rr * np.cos(th)[:, None]).astype(np.float32)
    my = (c[1] + rr * np.sin(th)[:, None]).astype(np.float32)
    gs = cv2.GaussianBlur(g.astype(np.float32), (0, 0), 2.0)
    I = cv2.remap(gs, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    M = cv2.remap(hw_d.astype(np.float32), mx, my, cv2.INTER_NEAREST, borderMode=cv2.BORDER_REPLICATE) > 0.5
    grad = np.zeros_like(I)
    grad[:, 1:-1] = -(I[:, 2:] - I[:, :-2]) / 2.0
    grad = np.clip(grad, 0, None)
    grad[M] = 0
    e = np.clip(grad / (np.percentile(grad, 95) + 1e-6), 0, 1)
    cost = -e + 0.35 * (((rel - 1) / a.contour_band) ** 2)[None, :]
    cost3 = np.concatenate([cost, cost, cost], 0)
    n = cost3.shape[0]
    D = np.full((n, K), np.inf, np.float32)
    B = np.zeros((n, K), np.int8)
    D[0] = cost3[0]
    for i in range(1, n):
        prev = D[i - 1]
        cand = np.stack([np.r_[np.inf, prev[:-1]], prev, np.r_[prev[1:], np.inf]])
        j = np.argmin(cand, 0)
        D[i] = cand[j, np.arange(K)] + cost3[i]
        B[i] = j - 1
    k = int(np.argmin(D[-1]))
    path = np.zeros(n, np.int32)
    for i in range(n - 1, -1, -1):
        path[i] = k
        k = int(np.clip(k + B[i, k], 0, K - 1))
    p = path[A:2 * A].astype(np.float32)
    ps = np.convolve(np.r_[p[-2:], p, p[:2]], np.ones(5) / 5, mode="valid")
    rad = R * np.interp(ps, np.arange(K), rel)
    pts = np.stack([c[0] + rad * np.cos(th), c[1] + rad * np.sin(th)], 1).astype(np.float32)
    return pts, float(e[np.arange(A), np.clip(np.round(p).astype(int), 0, K - 1)].mean())


# ============================================================================ 3. compartment decisions
def texture(g, inner, hw_d):
    vals = g[inner & ~hw_d]
    mean = float(vals.mean()) if vals.size > 20 else float("nan")
    t, _ = cv2.threshold(g[inner].reshape(-1, 1).astype(np.uint8), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    bright = inner & (g > t)
    bv = g[bright]
    return dict(roi_mean=mean, blob_frac=float(bright.sum() / max(inner.sum(), 1)),
                bright_mean=float(bv.mean()) if bv.size > 20 else float("nan"),
                homog=float(bv.std() / max(bv.mean(), 1)) if bv.size > 20 else float("nan"))


def analyse(g, priors, a, extra_roi=None, stem=None):
    """Snap boxes, detect hardware, assign it to compartments by maximum overlap, decide per level."""
    h, w = g.shape
    quads = {k: order_corners(priors[k]) for k in LEVELS}
    roi = make_roi(g.shape, [np.stack(list(quads.values()))] + list(extra_roi or []))
    hw = detect_hardware(g, roi, a)
    hw = fuse_hardware(hw, g, load_ext_mask(a, stem, g.shape) if stem else None, roi, a)
    G = grad_field(g, list(quads.values()), hw["mask_d"], a)
    res = {}
    for k in LEVELS:
        q0 = quads[k]
        q1, conf = snap_quad(G, q0, a)
        ratio = cv2.contourArea(q1) / max(cv2.contourArea(q0), 1.0)
        ok = conf >= a.snap_min_conf and a.area_lo <= ratio <= a.area_hi
        quad = q1 if ok else q0
        contour, used = quad, "quad"
        if a.contour == "polar":
            ref, c2 = polar_contour(g, quad, hw["mask_d"], a)
            if ref is not None and c2 >= 0.10:
                r2 = poly_mask(g.shape, ref).sum() / max(poly_mask(g.shape, quad).sum(), 1)
                if 0.85 <= r2 <= 1.2:
                    contour, used = ref, "polar"
        res[k] = dict(prior=q0, quad=quad, snap_conf=conf, snapped=bool(ok), contour=contour, contour_used=used,
                      body=poly_mask(g.shape, contour))
    for k in LEVELS:
        res[k]["band"] = poly_mask(g.shape, band_polygon(res[k]["quad"], a.zone_left, a.zone_width))
        up = gap_polygon(res[k - 1]["quad"], res[k]["quad"], a.gap_ext) if k > 1 else virtual_gap(res[k]["quad"], "top", a.gap_ext)
        dn = gap_polygon(res[k]["quad"], res[k + 1]["quad"], a.gap_ext) if k < 4 else virtual_gap(res[k]["quad"], "bottom", a.gap_ext)
        res[k]["gap_up"], res[k]["gap_dn"] = poly_mask(g.shape, up), poly_mask(g.shape, dn)
    lab, comps = hw["lab"], hw["comps"]
    N = (max(comps) if comps else 0) + 1
    cnt_band = {k: np.bincount(lab[res[k]["band"]], minlength=N) for k in LEVELS}
    cnt_body = {k: np.bincount(lab[res[k]["body"]], minlength=N) for k in LEVELS}
    cnt_gap = {k: np.bincount(lab[res[k]["gap_up"] | res[k]["gap_dn"]], minlength=N) for k in LEVELS}
    for k in LEVELS:
        cnt_band[k][0] = cnt_body[k][0] = cnt_gap[k][0] = 0
    # max-area assignment: each component belongs to the compartment where its band overlap is largest
    owner = {}
    for i in comps:
        counts = [cnt_band[k][i] for k in LEVELS]
        owner[i] = LEVELS[int(np.argmax(counts))] if max(counts) > 0 else 0
    assigned = {k: float(sum(cnt_band[k][i] for i in comps if owner[i] == k)) for k in LEVELS}
    total_assigned = max(sum(assigned.values()), 1.0)
    for k in LEVELS:
        r = res[k]
        area_b, area_band = max(int(r["body"].sum()), 1), max(int(r["band"].sum()), 1)
        cement_ids, hard_ids = [], []
        for i, f in comps.items():
            inside = cnt_body[k][i]
            contained = inside / max(f["area"], 1)
            cement_like = (inside > 0 and contained >= a.cement_contained and f["aspect"] < a.cement_aspect
                           and f["area"] / area_b >= a.cement_area and f["kind"] == "thick")
            (cement_ids if cement_like else hard_ids).append(i)
        r["hard_body"] = float(sum(cnt_body[k][i] for i in hard_ids) / area_b)
        r["hard_band"] = float(sum(cnt_band[k][i] for i in hard_ids) / area_band)
        r["gap_hw"] = float(sum(cnt_gap[k][i] for i in hard_ids) / max(int((r["gap_up"] | r["gap_dn"]).sum()), 1))
        r["cement_frac"] = float(sum(cnt_body[k][i] for i in cement_ids) / area_b)
        r["hw_share"] = assigned[k] / total_assigned
        r["hw_area_px"] = int(assigned[k])
        inner = cv2.erode(r["body"].astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
        r.update(texture(g, inner, hw["mask_d"]))
    for k in LEVELS:
        r = res[k]
        s_share = 1.0 if (r["hw_share"] >= a.tau_share and r["hard_band"] >= a.share_band_min) else 0.0
        r["hw_score"] = float(max(r["hard_body"] / a.tau_body, r["hard_band"] / a.tau_band, r["gap_hw"] / a.tau_gap, s_share))
    for k in LEVELS:
        r = res[k]
        others = [res[j]["roi_mean"] for j in LEVELS if j != k and res[j]["hw_score"] < 1 and not np.isnan(res[j]["roi_mean"])]
        ref = float(np.median(others)) if others else float("nan")
        blob_rel = r["bright_mean"] / ref if not np.isnan(ref) and not np.isnan(r["bright_mean"]) else float("nan")
        r["blob_rel"] = blob_rel
        cement_tex = (not np.isnan(blob_rel)) and blob_rel >= a.cement_rel and r["blob_frac"] >= a.cement_blob \
            and r["homog"] <= a.cement_homog
        near_tex = (not np.isnan(blob_rel)) and blob_rel >= 1 + 0.6 * (a.cement_rel - 1) and r["blob_frac"] >= a.cement_blob
        if r["hw_score"] >= 1:
            r["status"], r["reason"] = "metal", (f"score {r['hw_score']:.2f}: body {r['hard_body']:.3f} band {r['hard_band']:.3f} "
                                                 f"gap {r['gap_hw']:.3f} share {r['hw_share']:.2f}")
        elif r["cement_frac"] >= a.cement_area or cement_tex:
            r["status"], r["reason"] = "cement", f"compact bright mass {r['cement_frac']:.3f} / blob_rel {blob_rel:.2f}"
            r["hw_score"] = max(r["hw_score"], 1.0)
        elif r["hw_score"] >= a.uncertain_lo or near_tex:
            r["status"], r["reason"] = "uncertain", f"score {r['hw_score']:.2f}: below flag threshold, review"
        else:
            r["status"], r["reason"] = "clean", "no hardware or cement in this compartment"
    return res, hw


# ============================================================================ 4. nearby-image box transfer
def reg_features(g, hw_mask):
    r = cv2.resize(g, (RW, RH), interpolation=cv2.INTER_AREA).astype(np.float32)
    r = cv2.GaussianBlur(r, (0, 0), 2.0)
    mag = cv2.magnitude(cv2.Sobel(r, cv2.CV_32F, 1, 0), cv2.Sobel(r, cv2.CV_32F, 0, 1))
    mag = np.clip(mag / (np.percentile(mag, 99) + 1e-6), 0, 1).astype(np.float32)
    mk = cv2.dilate(cv2.resize(hw_mask.astype(np.uint8), (RW, RH), interpolation=cv2.INTER_NEAREST), np.ones((9, 9), np.uint8))
    return mag, (1 - mk).astype(np.uint8)


def descriptor(mag):
    d = cv2.resize(mag, (32, 64), interpolation=cv2.INTER_AREA).ravel()
    d = d - d.mean()
    return d / (np.linalg.norm(d) + 1e-6)


def init_warp(tgt_pts, src_pts):
    t0, t1 = tgt_pts.min(0), tgt_pts.max(0)
    s0, s1 = src_pts.min(0), src_pts.max(0)
    sc = (s1 - s0) / np.maximum(t1 - t0, 1.0)
    return np.array([[sc[0], 0, s0[0] - sc[0] * t0[0]], [0, sc[1], s0[1] - sc[1] * t0[1]]], np.float32)


def ecc_affine(tgt, src, mask, W0):
    W, cc = W0.astype(np.float32).copy(), 0.0
    for s in (0.25, 0.5, 1.0):
        t = cv2.resize(tgt, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
        i = cv2.resize(src, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
        m = cv2.resize(mask, None, fx=s, fy=s, interpolation=cv2.INTER_NEAREST)
        Ws = W.copy()
        Ws[:, 2] *= s
        try:
            cc, Ws = cv2.findTransformECC(t, i, Ws, cv2.MOTION_AFFINE,
                                          (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 100, 1e-5), m, 5)
        except cv2.error:
            return None, 0.0
        W = Ws.copy()
        W[:, 2] /= s
    return W, float(cc)


def transfer_boxes(tgt_mag, tgt_mask, tgt_init_r, templates, a, exclude=None):
    td = descriptor(tgt_mag)
    pool = sorted([t for t in templates if t["name"] != exclude], key=lambda t: -float(td @ t["desc"]))[:a.prefilter]
    results = []
    for t in pool:
        inits = []
        if a.init in ("identity", "both"):
            inits.append(np.eye(2, 3, dtype=np.float32))
        if a.init in ("landmarks", "both"):
            inits.append(init_warp(tgt_init_r.reshape(-1, 2), t["quads_r"].reshape(-1, 2)))
        W, cc = None, 0.0
        for W0 in inits:
            Wi_, cci = ecc_affine(tgt_mag, t["mag"], tgt_mask, W0)
            if Wi_ is not None and cci > cc:
                W, cc = Wi_, cci
        if W is None or cc < a.min_cc:
            continue
        Wi = cv2.invertAffineTransform(W)
        pts = t["quads_r"].reshape(-1, 2)
        results.append((cc, t["name"], ((Wi[:, :2] @ pts.T).T + Wi[:, 2]).reshape(4, 4, 2)))
    if not results:
        return None
    results.sort(key=lambda r: -r[0])
    top = results[:a.k]
    stack = np.stack([r[2] for r in top])
    med = np.median(stack, 0)
    height = np.median(med[:, :, 1].max(1) - med[:, :, 1].min(1))
    spread = float(np.linalg.norm(stack - med, axis=-1).mean() / max(height, 1.0)) if len(top) > 1 else 0.0
    order_ok = bool(np.all(np.diff(med.mean(1)[:, 1]) > 0))        # L1..L4 must descend the image
    return dict(quads_r=med.astype(np.float32), spread=spread, cc=[r[0] for r in top], names=[r[1] for r in top], order_ok=order_ok)


def load_paired_ap_quads(ap_lm_dir, lat_stem, lat_shape):
    """Bottom purple branch: Take AP view levels (L1-L4 names/coords in AP) and map to LAT (same height = same level)."""
    if not ap_lm_dir:
        return None
    ap_dir = Path(ap_lm_dir)
    pid = lat_stem[:-2] if (lat_stem.endswith("_2") or lat_stem.endswith("_1")) else lat_stem
    candidates = [ap_dir / f"{pid}_1.json", ap_dir / f"{lat_stem}.json"]
    jp = next((c for c in candidates if c.is_file()), None)
    if jp is None:
        return None
    try:
        d = json.loads(jp.read_text())
        ap_h = float(d.get("imageHeight") or lat_shape[0])
        verts_ap = load_landmarks(jp)
        if set(verts_ap) != set(LEVELS):
            return None
        scale_y = float(lat_shape[0]) / max(ap_h, 1.0)
        return {k: verts_ap[k] * np.array([1.0, scale_y], dtype=np.float32) for k in LEVELS}
    except Exception:
        return None


def map_ap_heights_to_lat_quads(base_lat_quads, ap_quads):
    """Project AP L1-L4 vertical heights (y_top, y_bottom) onto LAT anterior-posterior x-column."""
    mapped = np.zeros((4, 4, 2), dtype=np.float32)
    for i, k in enumerate(LEVELS):
        q_lat = order_corners(base_lat_quads[i]).copy()
        q_ap = order_corners(ap_quads[k])
        ap_y_top = 0.5 * float(q_ap[0, 1] + q_ap[1, 1])
        ap_y_bot = 0.5 * float(q_ap[2, 1] + q_ap[3, 1])
        lat_y_top = 0.5 * float(q_lat[0, 1] + q_lat[1, 1])
        lat_y_bot = 0.5 * float(q_lat[2, 1] + q_lat[3, 1])
        dy_top = ap_y_top - lat_y_top
        dy_bot = ap_y_bot - lat_y_bot
        q_lat[0, 1] += dy_top
        q_lat[1, 1] += dy_top
        q_lat[2, 1] += dy_bot
        q_lat[3, 1] += dy_bot
        mapped[i] = q_lat
    return mapped


# ============================================================================ outputs
def draw_overlay(g, res, hw, path):
    h, w = g.shape
    t = max(2, int(round(h / 900)))
    fs = max(0.6, h / 2200)
    ov = cv2.cvtColor(g, cv2.COLOR_GRAY2BGR)
    layer = ov.copy()
    layer[hw["mask"].astype(bool)] = (0, 0, 255)
    for k in LEVELS:
        layer[res[k]["body"]] = COLORS[res[k]["status"]]
    ov = cv2.addWeighted(layer, 0.35, ov, 0.65, 0)
    for k in LEVELS:
        r = res[k]
        cv2.polylines(ov, [np.round(r["prior"]).astype(np.int32)], True, (255, 255, 255), 1)
        cv2.polylines(ov, [np.round(r["quad"]).astype(np.int32)], True, (255, 200, 0), 1)
        cv2.polylines(ov, [np.round(r["contour"]).astype(np.int32)], True, COLORS[r["status"]], t)
        x, y = r["contour"][:, 0].min(), r["contour"][:, 1].min()
        tag = f"L{k} {r['status'].upper()} {r['hw_score']:.1f}" + (" SKIP" if r["skip"] else "")
        cv2.putText(ov, tag, (int(x), max(20, int(y) - 8)), cv2.FONT_HERSHEY_SIMPLEX, fs, COLORS[r["status"]], t, cv2.LINE_AA)
    cv2.imwrite(str(path), ov)


def write_json(path, name, shape, res):
    shapes = []
    for k in LEVELS:
        r = res[k]
        flags = dict(status=r["status"], skip=bool(r["skip"]), hw_score=round(r["hw_score"], 3),
                     box_source=r.get("box_source", "landmark"))
        for lbl, poly in ((f"L{k}", r["contour"]), (f"L{k} box", r["quad"])):
            shapes.append(dict(label=lbl, points=[[round(float(x), 1), round(float(y), 1)] for x, y in poly],
                               shape_type="polygon", flags=flags))
    Path(path).write_text(json.dumps(dict(version="5.2.1", flags=dict(source=f"implant_screen_v6 {VERSION}"), shapes=shapes,
                                           imagePath=name, imageHeight=shape[0], imageWidth=shape[1]), indent=1))


FIELDS = ["image", "level", "status", "skip", "hw_score", "box_source", "prior_iou", "snap_conf", "box_snapped",
          "hard_body", "hard_band", "gap_hw", "hw_share", "hw_area_px", "cement_frac", "blob_rel", "reason",
          "x_min", "y_min", "x_max", "y_max", "area_px", "TL_x", "TL_y", "TR_x", "TR_y", "BR_x", "BR_y", "BL_x", "BL_y"]


def row_for(name, k, r):
    ys, xs = np.where(r["body"])
    row = dict(image=name, level=f"L{k}", status=r["status"], skip=int(r["skip"]), hw_score=round(r["hw_score"], 3),
               box_source=r.get("box_source", "landmark"), prior_iou=r.get("prior_iou", ""), snap_conf=round(r["snap_conf"], 3),
               box_snapped=int(r["snapped"]), hard_body=round(r["hard_body"], 4), hard_band=round(r["hard_band"], 4),
               gap_hw=round(r["gap_hw"], 4), hw_share=round(r["hw_share"], 3), hw_area_px=r["hw_area_px"],
               cement_frac=round(r["cement_frac"], 4),
               blob_rel="" if np.isnan(r["blob_rel"]) else round(float(r["blob_rel"]), 3), reason=r["reason"],
               x_min=int(xs.min()) if len(xs) else "", y_min=int(ys.min()) if len(ys) else "",
               x_max=int(xs.max()) if len(xs) else "", y_max=int(ys.max()) if len(ys) else "", area_px=int(r["body"].sum()))
    for nm, (x, y) in zip(("TL", "TR", "BR", "BL"), r["quad"]):
        row[f"{nm}_x"], row[f"{nm}_y"] = round(float(x), 1), round(float(y), 1)
    return row


def provenance(a):
    src = Path(__file__).read_bytes()
    return dict(script="implant_screen_v6.py", version=VERSION, sha256=hashlib.sha256(src).hexdigest(),
                opencv=cv2.__version__, numpy=np.__version__, python=platform.python_version(),
                platform=platform.platform(), argv=sys.argv, args={k: v for k, v in vars(a).items() if k != "fn"},
                started=time.strftime("%Y-%m-%d %H:%M:%S"))


# ============================================================================ run
def cmd_run(a):
    out = Path(a.out)
    for sub in ("overlays", "masks", "json"):
        (out / sub).mkdir(parents=True, exist_ok=True)
    (out / "run_config.json").write_text(json.dumps(provenance(a), indent=1, default=str))
    lm_dir = Path(a.landmarks or a.images)
    paths = list_images(a.images)
    if a.limit:
        paths = paths[:a.limit]
    items = {}
    for p in paths:
        jp = lm_dir / f"{p.stem}.json"
        if not jp.exists():
            continue
        verts = load_landmarks(jp)
        if set(verts) != set(LEVELS):
            items[p.name] = dict(path=p, incomplete=True)
            continue
        t0 = time.time()
        g = read_gray(p)
        res, hw = analyse(g, verts, a, stem=p.stem)
        items[p.name] = dict(path=p, g=g, verts=verts, res=res, hw=hw, incomplete=False, sec=time.time() - t0)
    templates = []
    if a.transfer != "off":
        for name, d in items.items():
            if d["incomplete"]:
                continue
            r = d["res"]
            if not d["hw"]["comps"] and all(r[k]["status"] == "clean" and r[k]["snapped"] and r[k]["snap_conf"] >= a.pool_conf for k in LEVELS):
                h, w = d["g"].shape
                mag, _ = reg_features(d["g"], np.zeros(d["g"].shape, np.uint8))
                templates.append(dict(name=name, mag=mag, desc=descriptor(mag),
                                      quads_r=np.stack([r[k]["quad"] for k in LEVELS]) * np.array([RW / w, RH / h], np.float32)))
    rows, summary = [], []
    for name, d in items.items():
        if d["incomplete"]:
            summary.append(dict(image=name, hardware_components=0, transferred=0, n_skip=4, note="incomplete landmarks"))
            continue
        g, res, hw = d["g"], d["res"], d["hw"]
        h, w = g.shape
        transferred = 0
        if a.transfer != "off" and (hw["comps"] or any(res[k]["status"] != "clean" for k in LEVELS)) and len(templates) >= a.min_pool:
            mag, mask = reg_features(g, hw["mask"])
            init = np.stack([d["verts"][k] for k in LEVELS]) * np.array([RW / w, RH / h], np.float32)
            tr = transfer_boxes(mag, mask, init, templates, a, exclude=name)
            ap_quads = load_paired_ap_quads(getattr(a, "ap_landmarks", None), Path(name).stem, g.shape)
            qt = None
            src_tag = "transferred"
            if tr is not None and tr["spread"] <= a.max_spread and tr["order_ok"]:
                qt = tr["quads_r"] / np.array([RW / w, RH / h], np.float32)
                if ap_quads is not None:
                    # Fuse top purple branch (nearby LAT template transfer) + bottom purple branch (AP same-height level mapping)
                    qt_ap = map_ap_heights_to_lat_quads(qt, ap_quads)
                    qt = 0.65 * qt + 0.35 * qt_ap
                    src_tag = "transferred+ap_level"
            elif ap_quads is not None:
                # Fallback to bottom purple branch when nearby LAT template transfer fails
                base_q = np.stack([d["verts"][k] for k in LEVELS])
                qt = map_ap_heights_to_lat_quads(base_q, ap_quads)
                src_tag = "ap_level_mapped"
            if qt is not None:
                priors, src, ious = {}, {}, {}
                for i, k in enumerate(LEVELS):
                    ious[k] = round(quad_iou(g.shape, d["verts"][k], qt[i]), 3)
                    use_t = ious[k] < a.trust_iou
                    priors[k], src[k] = (qt[i] if use_t else d["verts"][k]), (src_tag if use_t else "landmark")
                if src_tag in src.values():
                    res, hw = analyse(g, priors, a, extra_roi=[np.stack([d["verts"][k] for k in LEVELS]), qt], stem=Path(name).stem)
                    for k in LEVELS:
                        res[k]["box_source"], res[k]["prior_iou"] = src[k], ious[k]
                    transferred = 1
        for k in LEVELS:
            res[k]["skip"] = int(res[k]["status"] in ("metal", "cement") or (res[k]["status"] == "uncertain" and a.skip_uncertain))
        stem = Path(name).stem
        draw_overlay(g, res, hw, out / "overlays" / f"{stem}_v6.png")
        labels, skipm = np.zeros(g.shape, np.uint8), np.zeros(g.shape, np.uint8)
        for k in LEVELS:
            labels[res[k]["body"]] = k
            if res[k]["skip"]:
                skipm[res[k]["body"]] = 255
        cv2.imwrite(str(out / "masks" / f"{stem}_labels.png"), labels)
        cv2.imwrite(str(out / "masks" / f"{stem}_skip.png"), skipm)
        cv2.imwrite(str(out / "masks" / f"{stem}_hardware.png"), hw["mask"] * 255)
        write_json(out / "json" / f"{stem}_v6.json", name, g.shape, res)
        for k in LEVELS:
            rows.append(row_for(name, k, res[k]))
        summary.append(dict(image=name, hardware_components=len(hw["comps"]), transferred=transferred,
                            n_skip=sum(res[k]["skip"] for k in LEVELS), note=""))
    with open(out / "boxes_v6.csv", "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=FIELDS, extrasaction="ignore")
        wr.writeheader()
        wr.writerows(rows)
    with open(out / "image_summary_v6.csv", "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=["image", "hardware_components", "transferred", "n_skip", "note"])
        wr.writeheader()
        wr.writerows(summary)
    print(f"{len(summary)} images | clean templates {len(templates)} | boxes transferred in "
          f"{sum(s['transferred'] for s in summary)} | {sum(s['n_skip'] for s in summary)} compartments flagged skip "
          f"-> {out/'boxes_v6.csv'}")


# ============================================================================ coords / validate / evaluate
def cmd_coords(a):
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for lp in sorted(Path(a.masks).glob("*_labels.png")):
        stem = lp.name[:-len("_labels.png")]
        lab = cv2.imread(str(lp), cv2.IMREAD_UNCHANGED)
        sk = cv2.imread(str(Path(a.masks) / f"{stem}_skip.png"), cv2.IMREAD_UNCHANGED)
        shapes = []
        for k in LEVELS:
            m = (lab == k).astype(np.uint8)
            if m.sum() == 0:
                continue
            cnt = max(cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[-2], key=cv2.contourArea)
            poly = cv2.approxPolyDP(cnt, a.epsilon * cv2.arcLength(cnt, True), True).reshape(-1, 2)
            box = order_corners(cv2.boxPoints(cv2.minAreaRect(cnt)))
            x, y, w, h = cv2.boundingRect(cnt)
            skip = int(sk is not None and (sk[m.astype(bool)] > 0).mean() >= 0.5)
            row = dict(image=stem, level=f"L{k}", skip=skip, x_min=x, y_min=y, x_max=x + w - 1, y_max=y + h - 1,
                       area_px=int(m.sum()), n_polygon_points=len(poly))
            for nm, (px, py) in zip(("TL", "TR", "BR", "BL"), box):
                row[f"{nm}_x"], row[f"{nm}_y"] = round(float(px), 1), round(float(py), 1)
            rows.append(row)
            shapes.append(dict(label=f"L{k}", points=poly.astype(float).tolist(), shape_type="polygon", flags=dict(skip=bool(skip))))
            shapes.append(dict(label=f"L{k} box", points=box.astype(float).tolist(), shape_type="polygon", flags=dict(skip=bool(skip))))
        (out / f"{stem}_coords.json").write_text(json.dumps(dict(version="5.2.1", shapes=shapes, imageHeight=int(lab.shape[0]),
                                                                 imageWidth=int(lab.shape[1])), indent=1))
    fields = ["image", "level", "skip", "x_min", "y_min", "x_max", "y_max", "area_px", "n_polygon_points",
              "TL_x", "TL_y", "TR_x", "TR_y", "BR_x", "BR_y", "BL_x", "BL_y"]
    with open(out / "coords.csv", "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        wr.writeheader()
        wr.writerows(rows)
    print(f"{len(rows)} compartments -> {out/'coords.csv'}")


def simulate_implant(g, quads, rng):
    g = g.copy()
    q = quads[int(rng.integers(0, 4))]
    cx, cy = q.mean(0)
    wv, hv = q[:, 0].max() - q[:, 0].min(), q[:, 1].max() - q[:, 1].min()
    p1 = (int(cx + 1.2 * wv), int(cy + 0.5 * hv))
    cv2.line(g, (int(cx), int(cy)), p1, 255, max(5, int(0.12 * wv)))
    cv2.line(g, (p1[0], int(cy - 1.5 * hv)), (p1[0], int(cy + 1.5 * hv)), 255, max(6, int(0.15 * wv)))
    return g


def cmd_validate(a):
    """Leave-one-out test of the box transfer on clean images (optionally with a simulated implant)."""
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rng = _CompatRNG(a.seed)
    lm_dir = Path(a.landmarks or a.images)
    data, templates = {}, []
    for p in list_images(a.images)[:a.limit or None]:
        jp = lm_dir / f"{p.stem}.json"
        if not jp.exists():
            continue
        verts = load_landmarks(jp)
        if set(verts) != set(LEVELS):
            continue
        g = read_gray(p)
        res, hw = analyse(g, verts, a)
        if not hw["comps"] and all(res[k]["status"] == "clean" and res[k]["snapped"] for k in LEVELS):
            h, w = g.shape
            q = np.stack([res[k]["quad"] for k in LEVELS])
            mag, _ = reg_features(g, np.zeros(g.shape, np.uint8))
            templates.append(dict(name=p.name, mag=mag, desc=descriptor(mag), quads_r=q * np.array([RW / w, RH / h], np.float32)))
            data[p.name] = dict(g=g, q=q)
    rows = []
    val_names = list(data)[:a.n_val]
    for name in val_names:
        g, q = data[name]["g"], data[name]["q"]
        h, w = g.shape
        gt = simulate_implant(g, q, rng) if a.simulate_implant else g
        roi = make_roi(g.shape, [q])
        hw = detect_hardware(gt, roi, a)
        mag, mask = reg_features(gt, hw["mask"])
        hv = float(np.median(q[:, :, 1].max(1) - q[:, :, 1].min(1)))
        init = (q + rng.uniform(-a.init_noise, a.init_noise, size=2) * hv) * np.array([RW / w, RH / h], np.float32)
        tr = transfer_boxes(mag, mask, init, templates, a, exclude=name)
        if tr is None:
            rows.append(dict(image=name, level="", iou="", centre_err_over_height="", note="transfer failed"))
            continue
        qt = tr["quads_r"] / np.array([RW / w, RH / h], np.float32)
        for i, k in enumerate(LEVELS):
            hv_k = max(q[i][:, 1].max() - q[i][:, 1].min(), 1)
            rows.append(dict(image=name, level=f"L{k}", iou=round(quad_iou(g.shape, q[i], qt[i]), 3),
                             centre_err_over_height=round(float(np.linalg.norm(qt[i].mean(0) - q[i].mean(0)) / hv_k), 3),
                             spread=round(tr["spread"], 3), note=""))
    with open(out / "transfer_validation.csv", "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=["image", "level", "iou", "centre_err_over_height", "spread", "note"], extrasaction="ignore")
        wr.writeheader()
        wr.writerows(rows)
    ok = [r for r in rows if r["iou"] != ""]
    for lv in ("L1", "L2", "L3", "L4"):
        v = np.array([r["iou"] for r in ok if r["level"] == lv], float)
        e = np.array([r["centre_err_over_height"] for r in ok if r["level"] == lv], float)
        if len(v):
            print(f"{lv}: median IoU {np.median(v):.2f} (IQR {np.percentile(v,25):.2f}-{np.percentile(v,75):.2f}), "
                  f"IoU>=0.5 in {np.mean(v>=0.5)*100:.0f}%, median centre error {np.median(e):.2f} heights, n={len(v)}")
    print(f"failed transfers: {sum(1 for r in rows if r['note'])} of {len(val_names)} images")


def auc_rank(scores, labels):
    s, y = np.asarray(scores, float), np.asarray(labels, int)
    pos, neg = s[y == 1], s[y == 0]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    allv = np.concatenate([pos, neg])
    ranks = np.argsort(np.argsort(allv)) + 1.0
    for v in np.unique(allv):                                     # average ranks over ties
        idx = allv == v
        ranks[idx] = ranks[idx].mean()
    return float((ranks[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def metrics(y, p):
    y, p = np.asarray(y, int), np.asarray(p, int)
    tp, fp, fn, tn = int(((p == 1) & (y == 1)).sum()), int(((p == 1) & (y == 0)).sum()), int(((p == 0) & (y == 1)).sum()), int(((p == 0) & (y == 0)).sum())
    sens = tp / max(tp + fn, 1)
    spec = tn / max(tn + fp, 1)
    prec = tp / max(tp + fp, 1)
    return dict(n=len(y), tp=tp, fp=fp, fn=fn, tn=tn, sensitivity=sens, specificity=spec, precision=prec,
                f1=2 * prec * sens / max(prec + sens, 1e-9), accuracy=(tp + tn) / max(len(y), 1))


def cmd_evaluate(a):
    """Compare predicted skip flags with manual labels (CSV: image, level, skip_gt). Patient-level bootstrap CIs."""
    pred = {(r["image"], r["level"]): r for r in csv.DictReader(open(a.pred))}
    gt = {(r["image"], r["level"]): int(r["skip_gt"]) for r in csv.DictReader(open(a.gt)) if r.get("skip_gt", "") != ""}
    keys = sorted(set(pred) & set(gt))
    if not keys:
        raise SystemExit("no overlapping (image, level) rows between --pred and --gt")
    y = np.array([gt[k] for k in keys])
    p = np.array([int(pred[k]["skip"]) for k in keys])
    sc = np.array([float(pred[k]["hw_score"]) for k in keys])
    imgs = sorted({k[0] for k in keys})
    rng = _CompatRNG(a.seed)
    boots = []
    for _ in range(a.bootstrap):
        pick = rng.choice(len(imgs), len(imgs), replace=True)            # resample images, not compartments
        idx = np.concatenate([[i for i, k in enumerate(keys) if k[0] == imgs[j]] for j in pick])
        m = metrics(y[idx], p[idx])
        boots.append((m["sensitivity"], m["specificity"], m["f1"]))
    boots = np.array(boots)
    ci = lambda col: (np.percentile(boots[:, col], 2.5), np.percentile(boots[:, col], 97.5))
    m = metrics(y, p)
    print(f"{len(keys)} compartments from {len(imgs)} images; skip prevalence {y.mean()*100:.0f}%")
    print(f"sensitivity {m['sensitivity']:.3f} (95% CI {ci(0)[0]:.3f}-{ci(0)[1]:.3f})  "
          f"specificity {m['specificity']:.3f} ({ci(1)[0]:.3f}-{ci(1)[1]:.3f})  F1 {m['f1']:.3f} ({ci(2)[0]:.3f}-{ci(2)[1]:.3f})")
    print(f"TP {m['tp']} FP {m['fp']} FN {m['fn']} TN {m['tn']} | AUC of hw_score {auc_rank(sc, y):.3f}")
    for lv in ("L1", "L2", "L3", "L4"):
        sel = [i for i, k in enumerate(keys) if k[1] == lv]
        if sel:
            mm = metrics(y[sel], p[sel])
            print(f"  {lv}: n={mm['n']} sens {mm['sensitivity']:.2f} spec {mm['specificity']:.2f} (FN {mm['fn']}, FP {mm['fp']})")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "disagreements.csv", "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["image", "level", "skip_gt", "skip_pred", "hw_score", "status", "reason"])
        for i, k in enumerate(keys):
            if y[i] != p[i]:
                wr.writerow([k[0], k[1], y[i], p[i], pred[k]["hw_score"], pred[k]["status"], pred[k]["reason"]])
    print(f"disagreements -> {out/'disagreements.csv'}")


# ============================================================================ selftest
def _synthetic(dirpath, rng):
    W, H = 500, 800
    img_dir, lm_dir = Path(dirpath) / "in", Path(dirpath) / "lm"
    img_dir.mkdir(parents=True, exist_ok=True)
    lm_dir.mkdir(parents=True, exist_ok=True)

    def build(name, dy, dx, sc, implant=False, bad_lm=False):
        img = np.full((H, W), 30, np.uint8)
        img[:, 80:430] = 95
        truth, quads = [], []
        for i in range(4):
            y0, x0 = int(140 + dy + i * 135 * sc), int(165 + dx)
            x1, y1 = int(x0 + 110 * sc), int(y0 + 100 * sc)
            m = np.zeros((H, W), np.uint8)
            cv2.rectangle(m, (x0 + 12, y0), (x1 - 12, y1), 1, -1)
            cv2.rectangle(m, (x0, y0 + 12), (x1, y1 - 12), 1, -1)
            b = m.astype(bool)
            img[b] = np.clip(150 + rng.normal(0, 10, b.sum()), 0, 255).astype(np.uint8)
            cv2.line(img, (x0 + 4, y0 + 3), (x1 - 4, y0 + 3), 215, 3)          # thin bright endplate line (must NOT be hardware)
            t = np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], np.float32)
            truth.append(t)
            quads.append(t + rng.normal(0, 2, (4, 2)))
        if implant:
            t2, t3, t4 = truth[1], truth[2], truth[3]
            x0, x1 = int(t2[0, 0]) + 20, int(t2[1, 0]) - 20
            y0, y1 = int(t2[0, 1]) + 20, int(t2[2, 1]) - 20
            img[y0:y1, x0:x1] = np.clip(225 + rng.normal(0, 3, (y1 - y0, x1 - x0)), 0, 255).astype(np.uint8)   # cement L2
            cy = int(t3[:, 1].mean())
            cv2.line(img, (int(t3[0, 0]) + 50, cy), (int(t3[1, 0]) + 90, cy + 40), 235, 16)                      # screw L3 (not saturated)
            cv2.line(img, (int(t3[1, 0]) + 90, int(t3[0, 1]) - 40), (int(t3[1, 0]) + 90, int(t4[2, 1]) + 20), 235, 18)  # rod
        lm = [q + (np.array([45, -70]) if bad_lm else 0) for q in quads]
        shapes = [{"label": f"L{i+1} c{j+1}", "points": [[float(p[0]), float(p[1])]], "shape_type": "point"}
                  for i, q in enumerate(lm) for j, p in enumerate(q)]
        cv2.imwrite(str(img_dir / f"{name}.png"), cv2.GaussianBlur(img, (0, 0), 0.8))
        (lm_dir / f"{name}.json").write_text(json.dumps({"shapes": shapes}))
        return np.array(truth)

    for i in range(8):
        build(f"clean{i}", rng.uniform(-30, 30), rng.uniform(-25, 25), rng.uniform(0.9, 1.1))
    return build("implant", 5, 10, 1.0, implant=True, bad_lm=True), img_dir, lm_dir


def cmd_selftest(a):
    rng = _CompatRNG(0)
    ok = True
    with tempfile.TemporaryDirectory() as tmp:
        truth, img_dir, lm_dir = _synthetic(tmp, rng)
        ns = build_parser().parse_args(["run", "--images", str(img_dir), "--landmarks", str(lm_dir), "--out", str(Path(tmp) / "o")])
        cmd_run(ns)
        rows = list(csv.DictReader(open(Path(tmp) / "o" / "boxes_v6.csv")))
        clean = [r for r in rows if r["image"] != "implant.png"]
        imp = {r["level"]: r for r in rows if r["image"] == "implant.png"}

        def check(name, cond):
            nonlocal ok
            print(("PASS " if cond else "FAIL ") + name)
            ok &= bool(cond)

        check("no false hardware on 8 clean images with thin bright endplate lines", all(r["status"] == "clean" for r in clean))
        check("implant image: L1 clean", imp["L1"]["status"] == "clean")
        check("implant image: L2 cement flagged", imp["L2"]["status"] == "cement" and imp["L2"]["skip"] == "1")
        check("implant image: L3 screw flagged", imp["L3"]["status"] == "metal" and imp["L3"]["skip"] == "1")
        check("implant image: L4 (rod band) flagged", imp["L4"]["skip"] == "1")
        shape = (800, 500)
        ious = [quad_iou(shape, truth[i], np.array([[float(imp[f'L{i+1}'][f'{n}_x']), float(imp[f'L{i+1}'][f'{n}_y'])] for n in ("TL", "TR", "BR", "BL")]))
                for i in range(4)]
        check(f"transferred boxes match truth (min IoU {min(ious):.2f} >= 0.8; landmarks were ~80 px off)", min(ious) >= 0.8)
        gt = Path(tmp) / "gt.csv"
        with open(gt, "w", newline="") as f:
            wr = csv.writer(f)
            wr.writerow(["image", "level", "skip_gt"])
            for r in rows:
                wr.writerow([r["image"], r["level"], 1 if r["image"] == "implant.png" and r["level"] in ("L2", "L3", "L4") else 0])
        ev = argparse.Namespace(pred=str(Path(tmp) / "o" / "boxes_v6.csv"), gt=str(gt), out=str(Path(tmp) / "ev"), bootstrap=200, seed=0)
        cmd_evaluate(ev)
        cmd_coords(argparse.Namespace(masks=str(Path(tmp) / "o" / "masks"), out=str(Path(tmp) / "co"), epsilon=0.004))
        check("coords converter wrote a CSV", (Path(tmp) / "co" / "coords.csv").exists())
    print("SELFTEST " + ("PASSED" if ok else "FAILED"))
    sys.exit(0 if ok else 1)


# ============================================================================ CLI
def add_args(s):
    g = s.add_argument
    g("--images", required=True)
    g("--landmarks")
    g("--ap-landmarks", help="optional folder of paired AP landmark JSONs (<pid>_1.json) to map AP L1-L4 vertical heights to LAT")
    g("--out", required=True)
    g("--limit", type=int, default=0)
    g("--seed", type=int, default=0)
    # hardware detection (all thresholds are relative to image size or per-image statistics)
    g("--th-kernel", type=float, default=0.05, help="top-hat kernel, fraction of the longer image side")
    g("--th-min", type=float, default=45.0)
    g("--th-frac", type=float, default=0.45)
    g("--floor-pct", type=float, default=80.0)
    g("--thick-min", type=float, default=0.0125, help="min hardware thickness, fraction of the longer image side")
    g("--core-cv-max", type=float, default=0.12)
    g("--bar-aspect", type=float, default=4.0)
    g("--bar-sat", type=float, default=0.5)
    g("--sat-thr", type=int, default=245)
    g("--sat-radius", type=float, default=0.03)
    g("--min-cc-frac", type=float, default=2e-5)
    # box refinement
    g("--snap-iter", type=int, default=2)
    g("--snap-range", type=float, default=0.2)
    g("--snap-angle", type=float, default=0.12)
    g("--snap-nd", type=int, default=21)
    g("--snap-na", type=int, default=13)
    g("--snap-lam", type=float, default=0.15)
    g("--snap-lam-ang", type=float, default=0.05)
    g("--snap-sigma", type=float, default=0.015)
    g("--snap-min-conf", type=float, default=0.05)
    g("--area-lo", type=float, default=0.6)
    g("--area-hi", type=float, default=1.7)
    g("--contour", choices=["quad", "polar"], default="quad")
    g("--contour-band", type=float, default=0.15)
    # compartment geometry and decisions
    g("--zone-left", type=float, default=0.15)
    g("--zone-width", type=float, default=1.0)
    g("--gap-ext", type=float, default=0.1)
    g("--tau-body", type=float, default=0.01)
    g("--tau-band", type=float, default=0.03)
    g("--tau-gap", type=float, default=0.03)
    g("--tau-share", type=float, default=0.5)
    g("--share-band-min", type=float, default=0.01)
    g("--uncertain-lo", type=float, default=0.5)
    g("--skip-uncertain", action="store_true")
    g("--cement-contained", type=float, default=0.7)
    g("--cement-aspect", type=float, default=2.5)
    g("--cement-area", type=float, default=0.05)
    g("--cement-rel", type=float, default=1.25)
    g("--cement-blob", type=float, default=0.25)
    g("--cement-homog", type=float, default=0.08)
    # nearby-image box transfer
    g("--transfer", choices=["auto", "off"], default="auto")
    g("--min-pool", type=int, default=3)
    g("--pool-conf", type=float, default=0.10)
    g("--trust-iou", type=float, default=0.5)
    g("--k", type=int, default=3)
    g("--prefilter", type=int, default=12)
    g("--min-cc", type=float, default=0.2)
    g("--max-spread", type=float, default=0.25)
    g("--init", choices=["landmarks", "identity", "both"], default="both")
    # optional external implant masks (e.g. ARNAI-style autoencoder masks from implant_ae.py)
    g("--ext-hw-dir", help="folder of <stem>_hardware.png masks (255 = implant)")
    g("--fuse", choices=["rule", "ext", "or", "and"], default="rule", help="how to combine the rule detector with --ext-hw-dir")
    g("--and-overlap", type=float, default=0.3, help="fraction of a rule component the external mask must cover (fuse=and)")


def build_parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd")
    sub.required = True
    r = sub.add_parser("run")
    add_args(r)
    r.set_defaults(fn=cmd_run)
    v = sub.add_parser("validate")
    add_args(v)
    v.add_argument("--n-val", type=int, default=30)
    v.add_argument("--simulate-implant", action="store_true")
    v.add_argument("--init-noise", type=float, default=0.6)
    v.set_defaults(fn=cmd_validate)
    c = sub.add_parser("coords")
    c.add_argument("--masks", required=True)
    c.add_argument("--out", required=True)
    c.add_argument("--epsilon", type=float, default=0.004)
    c.set_defaults(fn=cmd_coords)
    e = sub.add_parser("evaluate")
    e.add_argument("--pred", required=True)
    e.add_argument("--gt", required=True, help="CSV with columns image, level (L1..L4), skip_gt (0/1)")
    e.add_argument("--out", required=True)
    e.add_argument("--bootstrap", type=int, default=1000)
    e.add_argument("--seed", type=int, default=0)
    e.set_defaults(fn=cmd_evaluate)
    t = sub.add_parser("selftest")
    t.set_defaults(fn=cmd_selftest)
    return ap


def main():
    a = build_parser().parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()
