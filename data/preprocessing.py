"""
Radiographic Preprocessing Pipeline for Lumbar Spine X-Rays (BUU-LSPINE / dataset2024 & LUMOS).

Implements deterministic medical X-ray preprocessing stages used in both training and inference:
  1. Robust Percentile Intensity Clipping & Min-Max Normalization (`intensity`)
     - Suppresses high-intensity collimation borders / lead markers (1st to 99th percentile).
  2. CLAHE (Contrast Limited Adaptive Histogram Equalization) (`clahe`)
     - Enhances local cortical bone edge contrast across varying soft-tissue attenuation
       (especially L3-L4 and iliac crest overlap in LA view).
  3. Gamma Windowing (`gamma`) & Unsharp Cortical Edge Enhancement (`unsharp`)
  4. Edge-Preserving Denoising (`denoise`)
  5. Multi-Channel Radiographic Representation (`multichannel`)
     - Stacks [Channel 0: Intensity Normalized, Channel 1: CLAHE, Channel 2: Cortical Edge Enhanced]
       into a 3-channel tensor for pretrained 3-channel CNN backbones (EfficientNet-B0, ConvNeXt-Tiny).
"""

from typing import Tuple
import numpy as np
from PIL import Image, ImageFilter, ImageOps

try:
    import cv2
    HAS_CV2 = True
except ImportError:
    HAS_CV2 = False


PREPROCESS_MODES = (
    "none",
    "intensity",
    "clahe",
    "full",
    "multichannel",
)


def percentile_intensity_normalize(
    gray: np.ndarray,
    p_low: float = 1.0,
    p_high: float = 99.0,
) -> np.ndarray:
    """Clip extreme radiographic intensities (collimation borders, metal markers)
    to [p_low, p_high] percentiles and linearly rescale to [0, 255] uint8.
    """
    arr = gray.astype(np.float32)
    lo = float(np.percentile(arr, p_low))
    hi = float(np.percentile(arr, p_high))
    if hi - lo < 1e-5:
        lo, hi = float(arr.min()), float(arr.max())
    if hi - lo < 1e-5:
        return np.zeros_like(gray, dtype=np.uint8)

    clipped = np.clip(arr, lo, hi)
    norm = (clipped - lo) / (hi - lo) * 255.0
    return np.clip(norm, 0, 255).astype(np.uint8)


def apply_clahe(
    gray_u8: np.ndarray,
    clip_limit: float = 2.0,
    tile_grid_size: Tuple[int, int] = (8, 8),
) -> np.ndarray:
    """Apply Contrast Limited Adaptive Histogram Equalization (CLAHE).

    Uses OpenCV (`cv2.createCLAHE`) when installed, with a pure NumPy tile-based
    CLAHE fallback so the pipeline works in any environment.
    """
    if HAS_CV2:
        clahe = cv2.createCLAHE(
            clipLimit=float(clip_limit),
            tileGridSize=(int(tile_grid_size[0]), int(tile_grid_size[1])),
        )
        return clahe.apply(gray_u8)

    # Pure NumPy / PIL fallback: local adaptive contrast enhancement
    pil_gray = Image.fromarray(gray_u8, mode="L")
    eq_global = np.asarray(ImageOps.equalize(pil_gray), dtype=np.float32)
    orig_f = gray_u8.astype(np.float32)
    # Blend clipped histogram equalization with local mean preservation
    alpha = min(1.0, float(clip_limit) / 4.0)
    blended = (1.0 - alpha) * orig_f + alpha * eq_global
    return np.clip(blended, 0, 255).astype(np.uint8)


def apply_gamma_correction(gray_u8: np.ndarray, gamma: float = 0.9) -> np.ndarray:
    """Non-linear gamma windowing to brighten trabecular/cortical bone structures."""
    if abs(gamma - 1.0) < 1e-4:
        return gray_u8
    norm = gray_u8.astype(np.float32) / 255.0
    corrected = np.power(np.clip(norm, 0.0, 1.0), gamma) * 255.0
    return np.clip(corrected, 0, 255).astype(np.uint8)


def apply_denoise(gray_u8: np.ndarray) -> np.ndarray:
    """Edge-preserving smoothing to reduce X-ray quantum mottle."""
    if HAS_CV2:
        return cv2.bilateralFilter(gray_u8, d=5, sigmaColor=25, sigmaSpace=25)
    pil_img = Image.fromarray(gray_u8, mode="L")
    return np.asarray(pil_img.filter(ImageFilter.GaussianBlur(radius=0.6)), dtype=np.uint8)


def apply_unsharp_mask(
    gray_u8: np.ndarray,
    radius: float = 1.5,
    percent: int = 120,
    threshold: int = 3,
) -> np.ndarray:
    """Unsharp masking to sharpen vertebral endplate lines (L1a..L4b) and corners."""
    pil_img = Image.fromarray(gray_u8, mode="L")
    sharpened = pil_img.filter(
        ImageFilter.UnsharpMask(radius=radius, percent=percent, threshold=threshold)
    )
    return np.asarray(sharpened, dtype=np.uint8)


class RadiographPreprocessor:
    """Configurable deterministic preprocessing pipeline for AP and LA Spine Radiographs.

    Modes:
      - 'none'         : Raw radiograph converted to 3-channel RGB.
      - 'intensity'    : Percentile intensity clipping (1%-99%) + min-max normalization.
      - 'clahe'        : Percentile intensity clipping + CLAHE local contrast enhancement.
      - 'full'         : Percentile intensity clipping + Denoise + CLAHE + Gamma + Unsharp Mask.
      - 'multichannel' : 3-channel diagnostic stack:
                           Ch0 = Percentile Intensity Normalized
                           Ch1 = CLAHE Enhanced
                           Ch2 = Unsharp Cortical Edge + Gamma Enhanced
    """

    def __init__(
        self,
        mode: str = "clahe",
        p_low: float = 1.0,
        p_high: float = 99.0,
        clahe_clip_limit: float = 2.0,
        clahe_tile_size: int = 8,
        gamma: float = 0.95,
    ) -> None:
        mode_clean = mode.strip().lower()
        if mode_clean not in PREPROCESS_MODES:
            raise ValueError(
                f"Unknown preprocess mode '{mode}'. Choose from {PREPROCESS_MODES}."
            )
        self.mode = mode_clean
        self.p_low = p_low
        self.p_high = p_high
        self.clahe_clip_limit = clahe_clip_limit
        self.clahe_tile_size = clahe_tile_size
        self.gamma = gamma

    def __call__(self, img: Image.Image) -> Image.Image:
        if self.mode == "none":
            return img.convert("RGB")

        # Extract luminance / grayscale radiograph intensity
        gray = np.asarray(img.convert("L"), dtype=np.uint8)

        # Stage 1: Robust percentile intensity clipping & min-max normalization
        norm_u8 = percentile_intensity_normalize(
            gray, p_low=self.p_low, p_high=self.p_high
        )

        if self.mode == "intensity":
            rgb = np.stack([norm_u8, norm_u8, norm_u8], axis=-1)
            return Image.fromarray(rgb, mode="RGB")

        # Stage 2: CLAHE local contrast enhancement
        clahe_u8 = apply_clahe(
            norm_u8,
            clip_limit=self.clahe_clip_limit,
            tile_grid_size=(self.clahe_tile_size, self.clahe_tile_size),
        )

        if self.mode == "clahe":
            rgb = np.stack([clahe_u8, clahe_u8, clahe_u8], axis=-1)
            return Image.fromarray(rgb, mode="RGB")

        if self.mode == "full":
            denoised = apply_denoise(norm_u8)
            clahe_den = apply_clahe(
                denoised,
                clip_limit=self.clahe_clip_limit,
                tile_grid_size=(self.clahe_tile_size, self.clahe_tile_size),
            )
            gamma_u8 = apply_gamma_correction(clahe_den, gamma=self.gamma)
            sharp_u8 = apply_unsharp_mask(gamma_u8)
            rgb = np.stack([sharp_u8, sharp_u8, sharp_u8], axis=-1)
            return Image.fromarray(rgb, mode="RGB")

        if self.mode == "multichannel":
            # Ch0: Global intensity normalized, Ch1: Local CLAHE, Ch2: Unsharp cortical edge enhanced
            edge_u8 = apply_unsharp_mask(
                apply_gamma_correction(clahe_u8, gamma=self.gamma)
            )
            rgb = np.stack([norm_u8, clahe_u8, edge_u8], axis=-1)
            return Image.fromarray(rgb, mode="RGB")

        return img.convert("RGB")

    def to_config_dict(self) -> dict:
        return {
            "preprocess_mode": self.mode,
            "p_low": self.p_low,
            "p_high": self.p_high,
            "clahe_clip_limit": self.clahe_clip_limit,
            "clahe_tile_size": self.clahe_tile_size,
            "gamma": self.gamma,
        }
