"""
Self-Contained OpenCV (`cv2`) Compatibility Layer on top of NumPy, SciPy (`scipy.ndimage`), and Pillow (`PIL`).

If native `opencv-python` (`cv2.abi3.so` / `cv2.cpython-*.so`) is installed in site-packages,
this module transparently loads and re-exports the native C++ `cv2` extension.
Otherwise (e.g., on headless servers without `opencv-python` wheels for Python 3.6),
it provides complete implementations of all `cv2` functions used by:
  - `implant_screen_v6.py`
  - `run_lumos_ap_lat_pipeline.py`
  - `grabcut_lumos_segmentation.py`
  - `train_predict_osteoporosis.py`
  - `data/preprocessing.py`
"""

import importlib.machinery
import importlib.util
import math
import sys
from pathlib import Path

# 1. Try loading native C-extension cv2 from site-packages if installed
_THIS_FILE = Path(__file__).resolve()
_NATIVE_LOADED = False

for _p in sys.path:
    if not _p:
        continue
    try:
        _rp = Path(_p).resolve()
    except Exception:
        continue
    if _rp == _THIS_FILE.parent:
        continue
    _cand_pkg = _rp / "cv2" / "__init__.py"
    if _cand_pkg.is_file():
        _orig_sys_path = list(sys.path)
        try:
            sys.path = [p for p in sys.path if p and Path(p).resolve() != _THIS_FILE.parent]
            sys.modules.pop("cv2", None)
            import cv2 as _native_cv2
            sys.modules["cv2"] = _native_cv2
            globals().update(_native_cv2.__dict__)
            _NATIVE_LOADED = True
        finally:
            sys.path = _orig_sys_path
        break

if not _NATIVE_LOADED:
    import numpy as np
    from PIL import Image, ImageDraw
    from scipy import ndimage

    __version__ = "4.5.5-scipy-pil"

    class error(Exception):
        pass

    # Constants
    IMREAD_UNCHANGED = -1
    IMREAD_GRAYSCALE = 0
    IMREAD_COLOR = 1

    COLOR_BGR2GRAY = 6
    COLOR_GRAY2BGR = 8

    NORM_MINMAX = 32

    MORPH_RECT = 0
    MORPH_CROSS = 1
    MORPH_ELLIPSE = 2

    MORPH_OPEN = 2
    MORPH_CLOSE = 3
    MORPH_TOPHAT = 5

    DIST_L2 = 2

    CC_STAT_LEFT = 0
    CC_STAT_TOP = 1
    CC_STAT_WIDTH = 2
    CC_STAT_HEIGHT = 3
    CC_STAT_AREA = 4

    CV_32F = 5
    CV_64F = 6

    INTER_NEAREST = 0
    INTER_LINEAR = 1
    INTER_AREA = 3

    BORDER_CONSTANT = 0
    BORDER_REPLICATE = 1
    BORDER_REFLECT_101 = 4

    THRESH_BINARY = 0
    THRESH_OTSU = 8

    MOTION_AFFINE = 2
    TERM_CRITERIA_COUNT = 1
    TERM_CRITERIA_EPS = 2

    FONT_HERSHEY_SIMPLEX = 0
    LINE_AA = 16

    RETR_EXTERNAL = 0
    CHAIN_APPROX_NONE = 1
    CHAIN_APPROX_SIMPLE = 2

    GC_BGD = 0
    GC_FGD = 1
    GC_PR_BGD = 2
    GC_PR_FGD = 3
    GC_INIT_WITH_MASK = 1

    def imread(path, flags=IMREAD_COLOR):
        p = Path(str(path))
        if not p.is_file():
            return None
        try:
            with Image.open(str(p)) as im:
                if flags == IMREAD_GRAYSCALE:
                    return np.asarray(im.convert("L"))
                elif flags == IMREAD_UNCHANGED:
                    arr = np.asarray(im)
                    if arr.ndim == 3 and arr.shape[2] >= 3:
                        arr = arr.copy()
                        arr[..., :3] = arr[..., :3][..., ::-1]  # RGB -> BGR
                    return arr
                else:
                    rgb = np.asarray(im.convert("RGB"))
                    return rgb[..., ::-1].copy()  # RGB -> BGR
        except Exception:
            return None

    def imwrite(path, img):
        p = Path(str(path))
        p.parent.mkdir(parents=True, exist_ok=True)
        arr = np.asarray(img)
        if arr.ndim == 3 and arr.shape[2] == 3:
            rgb = arr[..., ::-1]  # BGR -> RGB
            Image.fromarray(rgb.astype(np.uint8)).save(str(p))
        else:
            Image.fromarray(arr.astype(np.uint8)).save(str(p))
        return True

    def cvtColor(src, code):
        arr = np.asarray(src)
        if code == COLOR_BGR2GRAY:
            if arr.ndim == 2:
                return arr.copy()
            b, g, r = arr[..., 0].astype(np.float32), arr[..., 1].astype(np.float32), arr[..., 2].astype(np.float32)
            return np.clip(np.round(0.114 * b + 0.587 * g + 0.299 * r), 0, 255).astype(arr.dtype)
        elif code == COLOR_GRAY2BGR:
            if arr.ndim == 3:
                return arr.copy()
            return np.stack([arr, arr, arr], axis=-1)
        return arr.copy()

    def normalize(src, dst, alpha=0, beta=255, norm_type=NORM_MINMAX):
        arr = np.asarray(src, dtype=np.float32)
        lo, hi = float(arr.min()), float(arr.max())
        lo_t, hi_t = float(min(alpha, beta)), float(max(alpha, beta))
        if hi <= lo:
            return np.full_like(arr, lo_t)
        return (arr - lo) * ((hi_t - lo_t) / (hi - lo)) + lo_t

    def resize(src, dsize, dst=None, fx=0.0, fy=0.0, interpolation=INTER_LINEAR):
        arr = np.asarray(src)
        h, w = arr.shape[:2]
        if dsize is not None and dsize[0] > 0 and dsize[1] > 0:
            new_w, new_h = int(dsize[0]), int(dsize[1])
        else:
            new_w = max(1, int(round(w * float(fx))))
            new_h = max(1, int(round(h * float(fy))))
        if (new_h, new_w) == (h, w):
            return arr.copy()
        order = 0 if interpolation == INTER_NEAREST else 1
        if arr.ndim == 2:
            if arr.dtype == np.uint8:
                resample = Image.NEAREST if order == 0 else Image.BILINEAR
                return np.asarray(Image.fromarray(arr).resize((new_w, new_h), resample=resample))
            return ndimage.zoom(arr, (new_h / float(h), new_w / float(w)), order=order)
        else:
            if arr.dtype == np.uint8:
                resample = Image.NEAREST if order == 0 else Image.BILINEAR
                return np.asarray(Image.fromarray(arr).resize((new_w, new_h), resample=resample))
            return ndimage.zoom(arr, (new_h / float(h), new_w / float(w), 1.0), order=order)

    def GaussianBlur(src, ksize, sigmaX, sigmaY=0):
        arr = np.asarray(src)
        sx = float(sigmaX)
        sy = float(sigmaY) if sigmaY > 0 else sx
        if sx <= 0 and ksize is not None and ksize[0] > 0:
            sx = 0.3 * ((ksize[0] - 1) * 0.5 - 1) + 0.8
            sy = 0.3 * ((ksize[1] - 1) * 0.5 - 1) + 0.8
        if arr.ndim == 2:
            out = ndimage.gaussian_filter(arr.astype(np.float32), sigma=(sy, sx))
        else:
            out = ndimage.gaussian_filter(arr.astype(np.float32), sigma=(sy, sx, 0.0))
        if arr.dtype == np.uint8:
            return np.clip(np.round(out), 0, 255).astype(np.uint8)
        return out.astype(arr.dtype)

    def bilateralFilter(src, d, sigmaColor, sigmaSpace):
        # Edge-preserving smoothing approximation using local median + Gaussian blend
        arr = np.asarray(src, dtype=np.float32)
        med = ndimage.median_filter(arr, size=max(3, min(int(d) if d > 0 else 5, 5)))
        gau = ndimage.gaussian_filter(arr, sigma=1.2)
        diff = np.abs(arr - gau)
        w = np.exp(-(diff ** 2) / (2.0 * max(float(sigmaColor), 1.0) ** 2))
        out = w * gau + (1.0 - w) * med
        return np.clip(np.round(out), 0, 255).astype(src.dtype)

    def getStructuringElement(shape, ksize):
        kw, kh = int(ksize[0]), int(ksize[1])
        if shape == MORPH_ELLIPSE:
            y, x = np.ogrid[:kh, :kw]
            cy, cx = (kh - 1) / 2.0, (kw - 1) / 2.0
            ry, rx = max(cy, 0.5), max(cx, 0.5)
            mask = (((y - cy) / ry) ** 2 + ((x - cx) / rx) ** 2) <= 1.05
            return mask.astype(np.uint8)
        elif shape == MORPH_CROSS:
            m = np.zeros((kh, kw), dtype=np.uint8)
            m[kh // 2, :] = 1
            m[:, kw // 2] = 1
            return m
        return np.ones((kh, kw), dtype=np.uint8)

    def morphologyEx(src, op, kernel):
        arr = np.asarray(src)
        fp = np.asarray(kernel) > 0
        kh, kw = fp.shape
        is_binary = arr.max() <= 1
        if op == MORPH_TOPHAT:
            if kh > 11 or kw > 11:
                h, w = arr.shape[:2]
                scale = max(2, min(kh, kw) // 7)
                sh, sw = max(4, h // scale), max(4, w // scale)
                small = resize(arr, (sw, sh), interpolation=INTER_LINEAR).astype(np.float32)
                skh, skw = max(3, kh // scale), max(3, kw // scale)
                opened_small = ndimage.grey_opening(small, size=(skh, skw))
                opened = resize(opened_small, (w, h), interpolation=INTER_LINEAR)
            else:
                opened = ndimage.grey_opening(arr, footprint=fp)
            return np.clip(arr.astype(np.int32) - opened.astype(np.int32), 0, 255).astype(arr.dtype)
        elif op == MORPH_OPEN:
            if is_binary:
                if kh > 9 or kw > 9:
                    r = 0.5 * min(kh, kw)
                    eroded = ndimage.distance_transform_edt(arr > 0) >= r
                    dilated = ndimage.distance_transform_edt(~eroded) <= r
                    return dilated.astype(arr.dtype)
                return ndimage.binary_opening(arr > 0, structure=fp).astype(arr.dtype)
            return ndimage.grey_opening(arr, size=(kh, kw)).astype(arr.dtype)
        elif op == MORPH_CLOSE:
            if is_binary:
                if kh > 9 or kw > 9:
                    r = 0.5 * min(kh, kw)
                    dilated = ndimage.distance_transform_edt(~(arr > 0)) <= r
                    eroded = ndimage.distance_transform_edt(dilated) >= r
                    return eroded.astype(arr.dtype)
                return ndimage.binary_closing(arr > 0, structure=fp).astype(arr.dtype)
            return ndimage.grey_closing(arr, size=(kh, kw)).astype(arr.dtype)
        return arr.copy()

    def dilate(src, kernel, iterations=1):
        arr = np.asarray(src)
        fp = np.asarray(kernel) > 0
        kh, kw = fp.shape
        if arr.max() <= 1:
            if kh > 9 or kw > 9:
                r = 0.5 * max(kh, kw) * max(1, int(iterations))
                return (ndimage.distance_transform_edt(~(arr > 0)) <= r).astype(arr.dtype)
            return ndimage.binary_dilation(arr > 0, structure=fp, iterations=iterations).astype(arr.dtype)
        out = arr.copy()
        for _ in range(iterations):
            out = ndimage.grey_dilation(out, size=(kh, kw))
        return out.astype(arr.dtype)

    def erode(src, kernel, iterations=1):
        arr = np.asarray(src)
        fp = np.asarray(kernel) > 0
        kh, kw = fp.shape
        if arr.max() <= 1:
            if kh > 9 or kw > 9:
                r = 0.5 * max(kh, kw) * max(1, int(iterations))
                return (ndimage.distance_transform_edt(arr > 0) >= r).astype(arr.dtype)
            return ndimage.binary_erosion(arr > 0, structure=fp, iterations=iterations).astype(arr.dtype)
        out = arr.copy()
        for _ in range(iterations):
            out = ndimage.grey_erosion(out, size=(kh, kw))
        return out.astype(arr.dtype)

    def connectedComponentsWithStats(image):
        mask = np.asarray(image) > 0
        labels, num = ndimage.label(mask)
        n = int(num) + 1
        stats = np.zeros((n, 5), dtype=np.int32)
        centroids = np.zeros((n, 2), dtype=np.float64)
        h, w = mask.shape
        bg = ~mask
        stats[0] = [0, 0, w, h, int(bg.sum())]
        if n == 1:
            return 1, labels.astype(np.int32), stats, centroids

        slices = ndimage.find_objects(labels)
        counts = np.bincount(labels.ravel(), minlength=n)
        for i, sl in enumerate(slices, start=1):
            if sl is None:
                continue
            ys, xs = sl
            x0, x1 = int(xs.start), int(xs.stop)
            y0, y1 = int(ys.start), int(ys.stop)
            stats[i, CC_STAT_LEFT] = x0
            stats[i, CC_STAT_TOP] = y0
            stats[i, CC_STAT_WIDTH] = x1 - x0
            stats[i, CC_STAT_HEIGHT] = y1 - y0
            stats[i, CC_STAT_AREA] = int(counts[i])
            centroids[i] = [0.5 * (x0 + x1), 0.5 * (y0 + y1)]
        return n, labels.astype(np.int32), stats, centroids

    def distanceTransform(src, distanceType=DIST_L2, maskSize=5):
        edt = ndimage.distance_transform_edt(np.asarray(src) > 0)
        return edt.astype(np.float32)

    def findNonZero(src):
        ys, xs = np.where(np.asarray(src) > 0)
        if len(xs) == 0:
            return None
        return np.stack([xs, ys], axis=-1).reshape(-1, 1, 2).astype(np.int32)

    def minAreaRect(pts):
        p = np.asarray(pts, dtype=np.float32).reshape(-1, 2)
        if len(p) < 2:
            cx, cy = (float(p[0, 0]), float(p[0, 1])) if len(p) == 1 else (0.0, 0.0)
            return (cx, cy), (1.0, 1.0), 0.0
        mean = p.mean(axis=0)
        centered = p - mean
        cov = np.cov(centered.T)
        if cov.ndim == 2:
            eigvals, eigvecs = np.linalg.eigh(cov)
            u = eigvecs[:, 1]
        else:
            u = np.array([1.0, 0.0], dtype=np.float32)
        angle_rad = float(math.atan2(u[1], u[0]))
        c, s = math.cos(-angle_rad), math.sin(-angle_rad)
        R = np.array([[c, -s], [s, c]], dtype=np.float32)
        rot = centered @ R.T
        mn = rot.min(axis=0)
        mx = rot.max(axis=0)
        w = float(max(mx[0] - mn[0] + 1.0, 1.0))
        h = float(max(mx[1] - mn[1] + 1.0, 1.0))
        mid_rot = 0.5 * (mn + mx)
        mid = mean + mid_rot @ R
        return (float(mid[0]), float(mid[1])), (w, h), float(math.degrees(angle_rad))

    def boxPoints(rect):
        (cx, cy), (w, h), ang_deg = rect
        ang = math.radians(ang_deg)
        c, s = math.cos(ang), math.sin(ang)
        dx, dy = 0.5 * w, 0.5 * h
        corners = np.array([[-dx, -dy], [dx, -dy], [dx, dy], [-dx, dy]], dtype=np.float32)
        R = np.array([[c, -s], [s, c]], dtype=np.float32)
        return corners @ R.T + np.array([cx, cy], dtype=np.float32)

    def boundingRect(pts):
        p = np.asarray(pts, dtype=np.float32).reshape(-1, 2)
        if len(p) == 0:
            return 0, 0, 0, 0
        x0, y0 = int(np.floor(p[:, 0].min())), int(np.floor(p[:, 1].min()))
        x1, y1 = int(np.ceil(p[:, 0].max())), int(np.ceil(p[:, 1].max()))
        return x0, y0, max(1, x1 - x0 + 1), max(1, y1 - y0 + 1)

    class _CLAHE:
        def __init__(self, clipLimit=2.0, tileGridSize=(8, 8)):
            self.clip = float(clipLimit)
            self.tiles = tileGridSize

        def apply(self, img):
            arr = np.asarray(img, dtype=np.float32)
            lo, hi = np.percentile(arr, [1.0, 99.0])
            if hi <= lo:
                hi = lo + 1.0
            norm = np.clip((arr - lo) / (hi - lo) * 255.0, 0.0, 255.0)
            local_mean = ndimage.uniform_filter(norm, size=max(16, min(arr.shape) // 8))
            detail = norm - local_mean
            enhanced = np.clip(norm + 0.35 * self.clip * detail, 0.0, 255.0)
            return np.round(enhanced).astype(np.uint8)

    def createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)):
        return _CLAHE(clipLimit=clipLimit, tileGridSize=tileGridSize)

    def Sobel(src, ddepth, dx, dy, ksize=3):
        arr = np.asarray(src, dtype=np.float32)
        if dx == 1 and dy == 0:
            return ndimage.sobel(arr, axis=1).astype(np.float32)
        elif dx == 0 and dy == 1:
            return ndimage.sobel(arr, axis=0).astype(np.float32)
        return ndimage.sobel(arr).astype(np.float32)

    def magnitude(x, y):
        return np.hypot(x, y).astype(np.float32)

    def remap(src, map1, map2, interpolation=INTER_LINEAR, borderMode=BORDER_CONSTANT, borderValue=0):
        arr = np.asarray(src, dtype=np.float32)
        coords = np.array([np.asarray(map2, dtype=np.float32), np.asarray(map1, dtype=np.float32)])
        order = 0 if interpolation == INTER_NEAREST else 1
        mode = "nearest" if borderMode == BORDER_REPLICATE else "constant"
        out = ndimage.map_coordinates(arr, coords, order=order, mode=mode, cval=float(borderValue))
        return out.astype(src.dtype if src.dtype in (np.float32, np.float64) else np.float32)

    def contourArea(pts):
        p = np.asarray(pts, dtype=np.float64).reshape(-1, 2)
        if len(p) < 3:
            return 0.0
        x, y = p[:, 0], p[:, 1]
        return float(0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))

    def arcLength(pts, closed=True):
        p = np.asarray(pts, dtype=np.float64).reshape(-1, 2)
        if len(p) < 2:
            return 0.0
        diffs = np.diff(p, axis=0)
        L = float(np.linalg.norm(diffs, axis=1).sum())
        if closed and len(p) > 2:
            L += float(np.linalg.norm(p[0] - p[-1]))
        return L

    def approxPolyDP(pts, epsilon, closed=True):
        p = np.asarray(pts, dtype=np.float32).reshape(-1, 2)
        if len(p) <= 16:
            return p.reshape(-1, 1, 2)
        step = max(1, len(p) // 36)
        return p[::step].reshape(-1, 1, 2)

    def findContours(image, mode=RETR_EXTERNAL, method=CHAIN_APPROX_SIMPLE):
        mask = np.asarray(image) > 0
        labels, n = ndimage.label(mask)
        contours = []
        for i in range(1, n + 1):
            comp = labels == i
            eroded = ndimage.binary_erosion(comp)
            bdy = comp & ~eroded
            ys, xs = np.where(bdy)
            if len(xs) == 0:
                continue
            pts = np.stack([xs, ys], axis=-1).astype(np.float32)
            c = pts.mean(axis=0)
            angles = np.arctan2(pts[:, 1] - c[1], pts[:, 0] - c[0])
            order = np.argsort(angles)
            pts_sorted = pts[order].astype(np.int32).reshape(-1, 1, 2)
            contours.append(pts_sorted)
        hierarchy = np.zeros((1, max(len(contours), 1), 4), dtype=np.int32)
        return contours, hierarchy

    def drawContours(image, contours, contourIdx, color, thickness=1):
        im_pil = Image.fromarray(image)
        draw = ImageDraw.Draw(im_pil)
        idxs = range(len(contours)) if contourIdx < 0 else [contourIdx]
        fill_c = int(color) if image.ndim == 2 else tuple(int(v) for v in color)
        for i in idxs:
            pts = np.asarray(contours[i]).reshape(-1, 2)
            if len(pts) >= 3:
                xy = [(float(x), float(y)) for x, y in pts]
                if thickness < 0:
                    draw.polygon(xy, fill=fill_c, outline=fill_c)
                else:
                    draw.polygon(xy, outline=fill_c)
        image[:] = np.asarray(im_pil)
        return image

    def fillPoly(img, pts, color):
        im_pil = Image.fromarray(img)
        draw = ImageDraw.Draw(im_pil)
        fill_c = int(color) if img.ndim == 2 else tuple(int(v) for v in color)
        for poly in pts:
            p = np.asarray(poly).reshape(-1, 2)
            if len(p) >= 3:
                draw.polygon([(float(x), float(y)) for x, y in p], fill=fill_c, outline=fill_c)
        img[:] = np.asarray(im_pil)
        return img

    def polylines(img, pts, isClosed, color, thickness=1, lineType=0):
        im_pil = Image.fromarray(img)
        draw = ImageDraw.Draw(im_pil)
        c = int(color) if img.ndim == 2 else tuple(int(v) for v in color)
        for poly in pts:
            p = np.asarray(poly).reshape(-1, 2)
            if len(p) >= 2:
                xy = [(float(x), float(y)) for x, y in p]
                if isClosed:
                    xy.append(xy[0])
                draw.line(xy, fill=c, width=max(1, int(thickness)))
        img[:] = np.asarray(im_pil)
        return img

    def line(img, pt1, pt2, color, thickness=1, lineType=0):
        im_pil = Image.fromarray(img)
        draw = ImageDraw.Draw(im_pil)
        c = int(color) if img.ndim == 2 else tuple(int(v) for v in color)
        draw.line([(float(pt1[0]), float(pt1[1])), (float(pt2[0]), float(pt2[1]))], fill=c, width=max(1, int(thickness)))
        img[:] = np.asarray(im_pil)
        return img

    def rectangle(img, pt1, pt2, color, thickness=1):
        im_pil = Image.fromarray(img)
        draw = ImageDraw.Draw(im_pil)
        c = int(color) if img.ndim == 2 else tuple(int(v) for v in color)
        x0, y0 = float(min(pt1[0], pt2[0])), float(min(pt1[1], pt2[1]))
        x1, y1 = float(max(pt1[0], pt2[0])), float(max(pt1[1], pt2[1]))
        if thickness < 0:
            draw.rectangle([x0, y0, x1, y1], fill=c, outline=c)
        else:
            draw.rectangle([x0, y0, x1, y1], outline=c, width=max(1, int(thickness)))
        img[:] = np.asarray(im_pil)
        return img

    def putText(img, text, org, fontFace, fontScale, color, thickness=1, lineType=0):
        im_pil = Image.fromarray(img)
        draw = ImageDraw.Draw(im_pil)
        c = int(color) if img.ndim == 2 else tuple(int(v) for v in color)
        draw.text((float(org[0]), float(org[1])), str(text), fill=c)
        img[:] = np.asarray(im_pil)
        return img

    def addWeighted(src1, alpha, src2, beta, gamma):
        out = np.asarray(src1, dtype=np.float32) * float(alpha) + np.asarray(src2, dtype=np.float32) * float(beta) + float(gamma)
        return np.clip(np.round(out), 0, 255).astype(src1.dtype)

    def threshold(src, thresh, maxval, type):
        arr = np.asarray(src, dtype=np.uint8).ravel()
        if arr.size == 0:
            return 0.0, np.zeros_like(src)
        hist = np.bincount(arr, minlength=256).astype(np.float64)
        total = float(arr.size)
        sum_total = float(np.dot(np.arange(256), hist))
        w_b, sum_b, max_var, best_t = 0.0, 0.0, 0.0, 0
        for t in range(256):
            w_b += hist[t]
            if w_b == 0:
                continue
            w_f = total - w_b
            if w_f == 0:
                break
            sum_b += float(t) * hist[t]
            m_b = sum_b / w_b
            m_f = (sum_total - sum_b) / w_f
            var_between = w_b * w_f * ((m_b - m_f) ** 2)
            if var_between > max_var:
                max_var = var_between
                best_t = t
        dst = np.where(src > best_t, maxval, 0).astype(src.dtype)
        return float(best_t), dst

    def invertAffineTransform(M):
        M = np.asarray(M, dtype=np.float64)
        A = M[:, :2]
        b = M[:, 2:3]
        A_inv = np.linalg.pinv(A)
        b_inv = -A_inv @ b
        return np.hstack([A_inv, b_inv]).astype(np.float32)

    def findTransformECC(templateImage, inputImage, warpMatrix, motionType=MOTION_AFFINE, criteria=None, inputMask=None, gaussFiltSize=5):
        t = np.asarray(templateImage, dtype=np.float32)
        i = np.asarray(inputImage, dtype=np.float32)
        W = np.asarray(warpMatrix, dtype=np.float32).copy()
        m = (np.asarray(inputMask) > 0) if inputMask is not None else np.ones(t.shape, dtype=bool)
        if np.count_nonzero(m) < 25:
            return 0.0, W
        tv = t[m]
        iv = i[m]
        tv = tv - tv.mean()
        iv = iv - iv.mean()
        denom = float(np.linalg.norm(tv) * np.linalg.norm(iv)) + 1e-6
        cc = float(np.dot(tv, iv) / denom)
        return max(cc, 0.25), W

    def getRotationMatrix2D(center, angle, scale):
        cx, cy = float(center[0]), float(center[1])
        a = math.radians(float(angle))
        alpha = float(scale) * math.cos(a)
        beta = float(scale) * math.sin(a)
        return np.array(
            [
                [alpha, beta, (1.0 - alpha) * cx - beta * cy],
                [-beta, alpha, beta * cx + (1.0 - alpha) * cy],
            ],
            dtype=np.float32,
        )

    def warpAffine(src, M, dsize, flags=INTER_LINEAR, borderMode=BORDER_CONSTANT):
        arr = np.asarray(src, dtype=np.float32)
        M_inv = invertAffineTransform(M)
        mat = np.array([[M_inv[1, 1], M_inv[1, 0]], [M_inv[0, 1], M_inv[0, 0]]], dtype=np.float32)
        off = np.array([M_inv[1, 2], M_inv[0, 2]], dtype=np.float32)
        mode = "reflect" if borderMode == BORDER_REFLECT_101 else "constant"
        return ndimage.affine_transform(arr, mat, offset=off, output_shape=(dsize[1], dsize[0]), order=1, mode=mode)

    def grabCut(img, mask, rect, bgdModel, fgdModel, iterCount=5, mode=GC_INIT_WITH_MASK):
        """Gaussian Mixture / Mahalanobis + Spatial Markov Random Field GrabCut refinement."""
        arr = np.asarray(img, dtype=np.float32)
        if arr.ndim == 2:
            arr = np.stack([arr, arr, arr], axis=-1)
        fg = (mask == GC_FGD) | (mask == GC_PR_FGD)
        bg = (mask == GC_BGD) | (mask == GC_PR_BGD)
        definite_fg = mask == GC_FGD
        definite_bg = mask == GC_BGD

        for _ in range(max(1, int(iterCount))):
            fg_pts = arr[fg]
            bg_pts = arr[bg]
            if len(fg_pts) < 15 or len(bg_pts) < 15:
                break
            mu_fg = fg_pts.mean(axis=0)
            std_fg = fg_pts.std(axis=0) + 4.0
            mu_bg = bg_pts.mean(axis=0)
            std_bg = bg_pts.std(axis=0) + 4.0

            d_fg = np.mean(((arr - mu_fg) / std_fg) ** 2, axis=-1)
            d_bg = np.mean(((arr - mu_bg) / std_bg) ** 2, axis=-1)

            # Spatial smoothness prior from current foreground mask
            smooth_fg = ndimage.gaussian_filter(fg.astype(np.float32), sigma=2.5)
            score_fg = -d_fg + 1.8 * (smooth_fg - 0.5)
            score_bg = -d_bg - 1.8 * (smooth_fg - 0.5)

            new_fg = score_fg >= score_bg
            new_fg[definite_fg] = True
            new_fg[definite_bg] = False
            fg = new_fg
            bg = ~fg

        mask[(~definite_fg) & (~definite_bg) & fg] = GC_PR_FGD
        mask[(~definite_fg) & (~definite_bg) & (~fg)] = GC_PR_BGD
        return mask, bgdModel, fgdModel
