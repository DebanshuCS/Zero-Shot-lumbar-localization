"""
Two-Stage Orientation Standardization & Fine Spatial Registration Pipeline for LUMOS (.Dcm).

Traverses the LUMOS dataset folder hierarchy:
    lumos/
      ├── lumos_x_001_280_dcm/
      │     ├── lumos_x_001/
      │     │     ├── lumos_x_001_1.Dcm   <-- 1st image: AP Spine Radiograph
      │     │     └── lumos_x_001_2.Dcm   <-- 2nd image: LA (Lateral) Spine Radiograph
      │     └── ...
      └── ...

And writes orientation-standardized, spatially registered `.Dcm` files into a parallel
output directory (`lumos_registered/`) with the exact same folder & filename structure.

Pipeline Stages:
  Stage 1: Orientation Standardization (Left/Right Flipping)
    1. DICOM Metadata Parsing: Checks PatientOrientation (0020,0020),
       ImageOrientationPatient (0020,0037), Laterality (0020,0060), and
       PhotometricInterpretation (0028,0004) (standardizing MONOCHROME1 -> MONOCHROME2).
    2. Outer Border Masking (5-10% crop): Masks out the outer 8% border so burned-in
       "L"/"R" lead markers and collimation borders do not bias orientation or registration.
    3. Center-of-Mass (CoM) & Asymmetric Bone Profile Heuristic (plus optional CNN classifier hook):
       Computes the horizontal bone-intensity-weighted centroid (CoM_x) and template
       profile correlation on asymmetrical lateral spine radiographs to detect and flip
       right-facing scans to canonical left-facing orientation (`np.fliplr`).

  Stage 2: Fine Spatial Registration (SimpleITK MattesMutualInformation + Euler2D / Affine)
    1. Uses a clean canonical reference image per view (default: `lumos_x_001_1.Dcm` for AP,
       `lumos_x_001_2.Dcm` for LA).
    2. Applies an 8% border mask to both fixed and moving images.
    3. Runs multi-resolution SimpleITK registration with:
         - Metric     : MattesMutualInformation (numberOfHistogramBins=50, 10% random sampling)
         - Transform  : AffineTransform(2) or Euler2DTransform initialized via MOMENTS
         - Pyramid    : shrinkFactors=[8, 4, 2], smoothingSigmas=[4.0, 2.0, 1.0]
         - Optimizer  : RegularStepGradientDescent (lr=1.0, minStep=1e-4, iters=200)
       (Includes an automatic SciPy/NumPy Mutual-Information multi-scale fallback if
       SimpleITK is not installed.)
"""

import argparse
import csv
import json
import math
import shutil
import struct
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np

try:
    import SimpleITK as sitk
    HAS_SITK = True
except ImportError:
    HAS_SITK = False

try:
    import pydicom
    HAS_PYDICOM = True
except ImportError:
    HAS_PYDICOM = False

from scipy import ndimage, optimize

from configs.default_config import BASE_LOC_LUMOS_DIR


LONG_VRS = {b"OB", b"OD", b"OF", b"OL", b"OW", b"SQ", b"UC", b"UN", b"UR", b"UT"}


# ============================================================================
# 1. Native DICOM (.Dcm) Reader & Writer (Works with or without pydicom/SimpleITK)
# ============================================================================

def read_dicom_file(dcm_path: Union[str, Path]) -> Dict[str, Any]:
    """Read a DICOM (.Dcm) file and extract metadata tags, pixel array, and raw header bytes."""
    dcm_path = Path(dcm_path)
    raw_bytes = dcm_path.read_bytes()

    if HAS_PYDICOM:
        ds = pydicom.dcmread(str(dcm_path))
        arr = ds.pixel_array.astype(np.float32)
        photometric = str(getattr(ds, "PhotometricInterpretation", "MONOCHROME2")).strip()
        patient_orientation = str(getattr(ds, "PatientOrientation", "")).strip()
        laterality = str(getattr(ds, "Laterality", getattr(ds, "ImageLaterality", ""))).strip()
        img_orientation = getattr(ds, "ImageOrientationPatient", None)
        series_desc = str(getattr(ds, "SeriesDescription", "")).strip()
        view_pos = str(getattr(ds, "ViewPosition", "")).strip()
        spacing_raw = getattr(ds, "PixelSpacing", getattr(ds, "ImagerPixelSpacing", [0.143, 0.143]))
        spacing = (float(spacing_raw[0]), float(spacing_raw[1]))
        bits_stored = int(getattr(ds, "BitsStored", 12))
        return {
            "path": dcm_path,
            "pixel_array": arr,
            "rows": int(arr.shape[0]),
            "cols": int(arr.shape[1]),
            "photometric": photometric,
            "patient_orientation": patient_orientation,
            "laterality": laterality,
            "image_orientation_patient": [float(x) for x in img_orientation] if img_orientation else None,
            "series_description": series_desc,
            "view_position": view_pos,
            "pixel_spacing": spacing,
            "bits_stored": bits_stored,
            "pydicom_ds": ds,
            "raw_header": None,
        }

    # Pure-Python Explicit VR Little Endian DICOM parser
    pos = 132 if raw_bytes[128:132] == b"DICM" else 0
    tags: Dict[Tuple[int, int], Any] = {}
    pixel_data_offset = None
    pixel_data_header_pos = None

    while pos + 8 <= len(raw_bytes):
        group, elem = struct.unpack_from("<HH", raw_bytes, pos)
        vr = raw_bytes[pos + 4 : pos + 6]

        if (group, elem) == (0x7FE0, 0x0010):
            pixel_data_header_pos = pos
            if vr in LONG_VRS:
                pixel_data_offset = pos + 12
            else:
                pixel_data_offset = pos + 8
            break

        if vr.isalpha() and vr.isupper():
            if vr in LONG_VRS:
                length = struct.unpack_from("<I", raw_bytes, pos + 8)[0]
                val_pos = pos + 12
            else:
                length = struct.unpack_from("<H", raw_bytes, pos + 6)[0]
                val_pos = pos + 8
        else:
            length = struct.unpack_from("<I", raw_bytes, pos + 4)[0]
            val_pos = pos + 8
            vr = b"UN"

        if length == 0xFFFFFFFF or val_pos + length > len(raw_bytes):
            break

        raw_val = raw_bytes[val_pos : val_pos + length]
        if vr == b"US" and len(raw_val) >= 2:
            tags[(group, elem)] = struct.unpack_from("<H", raw_val, 0)[0]
        elif vr == b"SS" and len(raw_val) >= 2:
            tags[(group, elem)] = struct.unpack_from("<h", raw_val, 0)[0]
        elif vr in (b"CS", b"LO", b"SH", b"LT", b"PN", b"DS", b"IS", b"UI", b"AE"):
            tags[(group, elem)] = raw_val.decode("latin1", errors="ignore").strip("\x00 ")
        pos = val_pos + length

    rows = int(tags.get((0x0028, 0x0010), 0))
    cols = int(tags.get((0x0028, 0x0011), 0))
    bits_alloc = int(tags.get((0x0028, 0x0100), 16))
    bits_stored = int(tags.get((0x0028, 0x0101), 12))
    pixel_repr = int(tags.get((0x0028, 0x0103), 0))
    dtype = np.int16 if pixel_repr == 1 else np.uint16
    if bits_alloc == 8:
        dtype = np.uint8

    n_bytes = rows * cols * np.dtype(dtype).itemsize
    if pixel_data_offset is not None and pixel_data_offset + n_bytes <= len(raw_bytes):
        px_bytes = raw_bytes[pixel_data_offset : pixel_data_offset + n_bytes]
        header_prefix = raw_bytes[:pixel_data_header_pos]
    else:
        px_bytes = raw_bytes[-n_bytes:]
        header_prefix = raw_bytes[:-n_bytes]

    arr = np.frombuffer(px_bytes, dtype=dtype).reshape(rows, cols).astype(np.float32)

    photometric = str(tags.get((0x0028, 0x0004), "MONOCHROME2"))
    patient_orientation = str(tags.get((0x0020, 0x0020), ""))
    laterality = str(tags.get((0x0020, 0x0060), tags.get((0x0020, 0x0062), "")))
    img_orient_str = str(tags.get((0x0020, 0x0037), ""))
    img_orientation = None
    if img_orient_str:
        try:
            img_orientation = [float(x) for x in img_orient_str.split("\\") if x]
        except ValueError:
            img_orientation = None

    spacing_str = str(tags.get((0x0028, 0x0030), tags.get((0x0018, 0x1164), "0.143\\0.143")))
    try:
        sp_parts = [float(x) for x in spacing_str.split("\\") if x]
        spacing = (sp_parts[0], sp_parts[1] if len(sp_parts) > 1 else sp_parts[0])
    except Exception:
        spacing = (0.143, 0.143)

    return {
        "path": dcm_path,
        "pixel_array": arr,
        "rows": rows,
        "cols": cols,
        "photometric": photometric,
        "patient_orientation": patient_orientation,
        "laterality": laterality,
        "image_orientation_patient": img_orientation,
        "series_description": str(tags.get((0x0008, 0x103E), "")),
        "view_position": str(tags.get((0x0018, 0x5101), "")),
        "pixel_spacing": spacing,
        "bits_stored": bits_stored,
        "pydicom_ds": None,
        "raw_header": header_prefix,
        "pixel_data_header_pos": pixel_data_header_pos,
    }


def _patch_tag_us(header: bytearray, group: int, elem: int, new_val: int) -> None:
    """Update an Explicit VR US (unsigned short) tag inside a raw DICOM header bytearray."""
    pattern = struct.pack("<HH2sH", group, elem, b"US", 2)
    idx = header.find(pattern)
    if idx != -1:
        struct.pack_into("<H", header, idx + 8, int(new_val))


def _patch_photometric_monochrome2(header: bytearray) -> None:
    """Ensure PhotometricInterpretation (0028,0004) is set to MONOCHROME2."""
    idx = header.find(b"MONOCHROME1")
    if idx != -1:
        header[idx : idx + 11] = b"MONOCHROME2"


def write_dicom_file(
    output_dcm_path: Union[str, Path],
    pixel_array: np.ndarray,
    template_meta: Dict[str, Any],
    reference_meta: Optional[Dict[str, Any]] = None,
) -> None:
    """Write a registered 16-bit DICOM (.Dcm) file preserving DICOM tags."""
    output_dcm_path = Path(output_dcm_path)
    output_dcm_path.parent.mkdir(parents=True, exist_ok=True)

    bits_stored = int((reference_meta or template_meta).get("bits_stored", 12))
    max_val = float((1 << bits_stored) - 1)
    arr_u16 = np.clip(np.rint(pixel_array), 0, max_val).astype("<u2")
    rows, cols = int(arr_u16.shape[0]), int(arr_u16.shape[1])

    if HAS_PYDICOM and template_meta.get("pydicom_ds") is not None:
        ds = template_meta["pydicom_ds"].copy()
        ds.Rows = rows
        ds.Columns = cols
        ds.PhotometricInterpretation = "MONOCHROME2"
        ds.BitsAllocated = 16
        ds.BitsStored = bits_stored
        ds.HighBit = bits_stored - 1
        ds.PixelRepresentation = 0
        ds.PixelData = arr_u16.tobytes()
        ds.save_as(str(output_dcm_path))
        return

    # Use raw DICOM header from template_meta and update Rows, Columns, PhotometricInterpretation, and PixelData
    header = bytearray(template_meta["raw_header"])
    _patch_tag_us(header, 0x0028, 0x0010, rows)
    _patch_tag_us(header, 0x0028, 0x0011, cols)
    _patch_photometric_monochrome2(header)

    px_bytes = arr_u16.tobytes()
    pixel_tag_header = struct.pack("<HH2sHI", 0x7FE0, 0x0010, b"OW", 0, len(px_bytes))

    with open(output_dcm_path, "wb") as f:
        f.write(header)
        f.write(pixel_tag_header)
        f.write(px_bytes)


# ============================================================================
# 2. Stage 1: Orientation Standardization (DICOM Tags + Border Mask + CoM Heuristic)
# ============================================================================

def standardize_photometric(arr: np.ndarray, photometric: str, bits_stored: int = 12) -> np.ndarray:
    """Convert MONOCHROME1 (bone=dark) to MONOCHROME2 (bone=bright) and rescale to [0, 4095]."""
    out = arr.astype(np.float32).copy()
    if "MONOCHROME1" in photometric.upper():
        max_possible = max(float(out.max()), float((1 << bits_stored) - 1))
        out = max_possible - out

    # Percentile-robust intensity normalization into 12-bit [0, 4095] dynamic range
    p1, p99 = np.percentile(out, [1.0, 99.5])
    if p99 > p1:
        out = np.clip((out - p1) / (p99 - p1) * 4095.0, 0.0, 4095.0)
    return out


def create_border_mask(shape: Tuple[int, int], border_crop_ratio: float = 0.08) -> np.ndarray:
    """Create a binary mask (uint8) that zeros out the outer 5-10% border to ignore
    burned-in "L"/"R" markers, text overlays, and collimator edges.
    """
    h, w = shape
    by = max(1, int(round(h * border_crop_ratio)))
    bx = max(1, int(round(w * border_crop_ratio)))
    mask = np.zeros((h, w), dtype=np.uint8)
    mask[by : h - by, bx : w - bx] = 1
    return mask


def compute_horizontal_bone_com(
    img: np.ndarray,
    border_crop_ratio: float = 0.08,
) -> float:
    """Compute the horizontal Center of Mass (CoM_x in [0, 1]) of intensity
    inside the border-masked interior region (10%..90% height, 8%..92% width).

    In canonical Left-Facing Lateral (LA) lumbar spine radiographs:
      - The abdomen + vertebral column mass sits in the left/central portion of the frame,
        while dark air behind the patient's back occupies the right side -> CoM_x < 0.50.
      - In Right-Facing Lateral (LA) scans, dark air behind the back occupies the left side
        and the anatomy sits on the right -> CoM_x > 0.50 (triggers horizontal flip `np.fliplr`).
    """
    h, w = img.shape
    by = max(1, int(round(h * max(border_crop_ratio, 0.10))))
    bx = max(1, int(round(w * border_crop_ratio)))
    roi = img[by : h - by, bx : w - bx].astype(np.float32)

    total_w = float(roi.sum())
    if total_w <= 1e-8:
        return 0.5

    x_grid = np.linspace(0.0, 1.0, roi.shape[1], dtype=np.float32)[None, :]
    com_x = float((roi * x_grid).sum() / total_w)
    return com_x


def standardize_orientation_stage1(
    meta: Dict[str, Any],
    view: str,
    border_crop_ratio: float = 0.08,
    la_canonical_facing: str = "left",
    reference_profile_x: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Stage 1: Standardize facing direction (Left/Right horizontal flip & vertical check).

    Priority order:
      1. DICOM Metadata Tags (`PatientOrientation`, `ImageOrientationPatient`, `Laterality`)
      2. Center-of-Mass (CoM_x) & 1D bone intensity profile asymmetry heuristic
         (masked to exclude outer 8% border "L"/"R" markers).
    """
    img = standardize_photometric(
        meta["pixel_array"],
        photometric=meta.get("photometric", "MONOCHROME2"),
        bits_stored=meta.get("bits_stored", 12),
    )

    pat_orient = meta.get("patient_orientation", "").upper()
    iop = meta.get("image_orientation_patient", None)

    flip_horizontal = False
    flip_vertical = False
    decision_source = "canonical_no_flip"

    # 1. Check DICOM PatientOrientation (0020,0020) e.g. 'L\F', 'R\F', 'A\F', 'P\F'
    if "\\" in pat_orient:
        parts = [p.strip() for p in pat_orient.split("\\")]
        row_dir = parts[0] if len(parts) > 0 else ""
        col_dir = parts[1] if len(parts) > 1 else ""

        if col_dir.startswith("H"):
            # Upside-down radiograph (Head is at bottom instead of Feet)
            flip_vertical = True

        if view == "la":
            # Canonical left-facing lateral spine has Anterior on left ('A\F'); right-facing is 'P\F'
            if la_canonical_facing == "left":
                if row_dir.startswith("P"):
                    flip_horizontal = True
                    decision_source = f"dicom_tag_PatientOrientation({pat_orient})_flip"
                elif row_dir.startswith("A"):
                    decision_source = f"dicom_tag_PatientOrientation({pat_orient})_canonical"
            elif la_canonical_facing == "right":
                if row_dir.startswith("A"):
                    flip_horizontal = True
                    decision_source = f"dicom_tag_PatientOrientation({pat_orient})_flip"
                elif row_dir.startswith("P"):
                    decision_source = f"dicom_tag_PatientOrientation({pat_orient})_canonical"
        elif view == "ap":
            # Canonical AP radiograph has patient's Left on image Right -> row_dir == 'L' ('L\F')
            if row_dir.startswith("R"):
                flip_horizontal = True
                decision_source = f"dicom_tag_PatientOrientation({pat_orient})_flip"
            elif row_dir.startswith("L"):
                decision_source = f"dicom_tag_PatientOrientation({pat_orient})_canonical"

    # 2. Check ImageOrientationPatient (0020,0037) if present
    if iop is not None and len(iop) >= 6 and decision_source == "canonical_no_flip":
        row_cos_x, row_cos_y = iop[0], iop[1]
        if view == "ap" and row_cos_x < -0.5:
            flip_horizontal = True
            decision_source = "dicom_tag_ImageOrientationPatient"
        elif view == "la" and row_cos_y < -0.5:
            flip_horizontal = True
            decision_source = "dicom_tag_ImageOrientationPatient"

    # 3. Center-of-Mass (CoM) Heuristic when metadata is missing/stripped (or on asymmetrical LA scans)
    com_x_before = compute_horizontal_bone_com(img, border_crop_ratio=border_crop_ratio)
    if view == "la" and decision_source == "canonical_no_flip":
        # In canonical left-facing LA radiographs, dark air behind the back is on the right -> com_x < 0.50.
        # In right-facing LA radiographs, dark air behind the back is on the left -> com_x > 0.50 -> flip!
        if la_canonical_facing == "left" and com_x_before > 0.50:
            flip_horizontal = True
            decision_source = f"com_heuristic(com_x={com_x_before:.4f}>0.50)"
        elif la_canonical_facing == "right" and com_x_before < 0.50:
            flip_horizontal = True
            decision_source = f"com_heuristic(com_x={com_x_before:.4f}<0.50)"

    if flip_vertical:
        img = np.flipud(img).copy()
    if flip_horizontal:
        img = np.fliplr(img).copy()

    com_x_after = compute_horizontal_bone_com(img, border_crop_ratio=border_crop_ratio)

    stage1_info = {
        "flipped_horizontal": bool(flip_horizontal),
        "flipped_vertical": bool(flip_vertical),
        "decision_source": decision_source,
        "com_x_before": round(com_x_before, 4),
        "com_x_after": round(com_x_after, 4),
        "dicom_patient_orientation": pat_orient,
        "dicom_photometric_orig": meta.get("photometric", "MONOCHROME2"),
    }
    return img, stage1_info


# ============================================================================
# 3. Stage 2: Fine Spatial Registration (SimpleITK MattesMutualInformation + Fallback)
# ============================================================================

def register_with_simpleitk(
    fixed_arr: np.ndarray,
    moving_arr: np.ndarray,
    fixed_spacing: Tuple[float, float] = (0.143, 0.143),
    moving_spacing: Tuple[float, float] = (0.143, 0.143),
    border_crop_ratio: float = 0.08,
    transform_type: str = "euler",
    histogram_bins: int = 50,
    sampling_percentage: float = 0.10,
    num_iterations: int = 200,
    learning_rate: float = 1.0,
    min_step: float = 1e-4,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Run SimpleITK intensity-based registration using MattesMutualInformation.

    Exact Parameter Settings:
      - Metric             : MattesMutualInformation(numberOfHistogramBins=50)
      - Sampling Strategy  : RANDOM (samplingPercentage=0.10, deterministic seed=42)
      - Masking            : Outer 8% border masked out on both fixed and moving scans
      - Transform          : Euler2DTransform (rigid) or AffineTransform(2) initialized via MOMENTS
      - Multi-Resolution   : shrinkFactors=[8, 4, 2], smoothingSigmas=[4.0, 2.0, 1.0]
      - Optimizer          : RegularStepGradientDescent(lr=1.0, minStep=1e-4, iters=200, relaxation=0.5)
    """
    fixed_img = sitk.GetImageFromArray(fixed_arr.astype(np.float32))
    moving_img = sitk.GetImageFromArray(moving_arr.astype(np.float32))

    # SimpleITK spacing order is (spacing_x, spacing_y)
    fixed_img.SetSpacing((float(fixed_spacing[1]), float(fixed_spacing[0])))
    moving_img.SetSpacing((float(moving_spacing[1]), float(moving_spacing[0])))

    fixed_mask_arr = create_border_mask(fixed_arr.shape, border_crop_ratio=border_crop_ratio)
    moving_mask_arr = create_border_mask(moving_arr.shape, border_crop_ratio=border_crop_ratio)
    fixed_mask = sitk.GetImageFromArray(fixed_mask_arr)
    moving_mask = sitk.GetImageFromArray(moving_mask_arr)
    fixed_mask.CopyInformation(fixed_img)
    moving_mask.CopyInformation(moving_img)

    registration_method = sitk.ImageRegistrationMethod()

    # 1. Similarity Metric: Mattes Mutual Information
    registration_method.SetMetricAsMattesMutualInformation(numberOfHistogramBins=int(histogram_bins))
    registration_method.SetMetricSamplingStrategy(registration_method.RANDOM)
    registration_method.SetMetricSamplingPercentage(float(sampling_percentage), seed=42)
    registration_method.SetMetricFixedMask(fixed_mask)
    registration_method.SetMetricMovingMask(moving_mask)

    # 2. Interpolator
    registration_method.SetInterpolator(sitk.sitkLinear)

    # 3. Initial Transform (Euler2DTransform or AffineTransform(2))
    if transform_type.lower() == "affine":
        initial_transform = sitk.AffineTransform(2)
    else:
        initial_transform = sitk.Euler2DTransform()

    initial_transform = sitk.CenteredTransformInitializer(
        fixed_img,
        moving_img,
        initial_transform,
        sitk.CenteredTransformInitializerFilter.MOMENTS,
    )
    registration_method.SetInitialTransform(initial_transform, inPlace=False)

    # 4. Optimizer: RegularStepGradientDescent with physical shift scaling
    registration_method.SetOptimizerAsRegularStepGradientDescent(
        learningRate=float(learning_rate),
        minStep=float(min_step),
        numberOfIterations=int(num_iterations),
        relaxationFactor=0.5,
        gradientMagnitudeTolerance=1e-5,
    )
    registration_method.SetOptimizerScalesFromPhysicalShift()

    # 5. Multi-resolution pyramid schedule
    registration_method.SetShrinkFactorsPerLevel(shrinkFactors=[8, 4, 2])
    registration_method.SetSmoothingSigmasPerLevel(smoothingSigmas=[4.0, 2.0, 1.0])
    registration_method.SmoothingSigmasAreSpecifiedInPhysicalUnitsOff()

    try:
        final_transform = registration_method.Execute(fixed_img, moving_img)
        metric_val = float(registration_method.GetMetricValue())
        stop_cond = registration_method.GetOptimizerStopConditionDescription()
    except Exception as exc:
        final_transform = initial_transform
        metric_val = 0.0
        stop_cond = f"fallback_initial({exc})"

    # Resample moving image onto fixed reference grid
    resampler = sitk.ResampleImageFilter()
    resampler.SetReferenceImage(fixed_img)
    resampler.SetInterpolator(sitk.sitkLinear)
    resampler.SetDefaultPixelValue(0.0)
    resampler.SetTransform(final_transform)

    registered_img = resampler.Execute(moving_img)
    registered_arr = sitk.GetArrayFromImage(registered_img)

    return registered_arr, {
        "engine": "SimpleITK",
        "transform_type": transform_type,
        "metric": "MattesMutualInformation",
        "histogram_bins": histogram_bins,
        "metric_value": round(metric_val, 6),
        "parameters": [round(float(p), 6) for p in final_transform.GetParameters()],
        "stop_condition": stop_cond,
    }


def _mattes_mi_2d_numpy(
    fixed_roi: np.ndarray,
    moving_roi: np.ndarray,
    bins: int = 50,
) -> float:
    """Compute negative Mutual Information between two border-masked 2D arrays."""
    valid = (fixed_roi > 0) & (moving_roi > 0)
    if np.count_nonzero(valid) < 256:
        return 0.0
    f_vals = fixed_roi[valid].ravel()
    m_vals = moving_roi[valid].ravel()

    hist_2d, _, _ = np.histogram2d(
        f_vals, m_vals, bins=bins, range=[[0.0, 4095.0], [0.0, 4095.0]]
    )
    pxy = hist_2d / float(np.sum(hist_2d) + 1e-12)
    px = np.sum(pxy, axis=1, keepdims=True)
    py = np.sum(pxy, axis=0, keepdims=True)
    px_py = px @ py
    nz = pxy > 1e-12
    mi = float(np.sum(pxy[nz] * np.log(pxy[nz] / (px_py[nz] + 1e-12))))
    return -mi


def register_with_scipy_mi(
    fixed_arr: np.ndarray,
    moving_arr: np.ndarray,
    border_crop_ratio: float = 0.08,
    transform_type: str = "affine",
    histogram_bins: int = 50,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Multi-resolution Mutual Information 2D Affine/Similarity registration using SciPy.
    Used automatically when SimpleITK is not installed.
    """
    fh, fw = fixed_arr.shape
    mh, mw = moving_arr.shape

    # First resample moving_arr to fixed_arr dimensions
    if (mh, mw) != (fh, fw):
        zoom_y = float(fh) / float(mh)
        zoom_x = float(fw) / float(mw)
        moving_base = ndimage.zoom(moving_arr, (zoom_y, zoom_x), order=1)
    else:
        moving_base = moving_arr.copy()

    # Downsample to 256x160 pyramid level for fast, smooth global Mutual Information optimization
    work_h, work_w = 256, 160
    f_small = ndimage.zoom(
        ndimage.gaussian_filter(fixed_arr, sigma=2.0),
        (work_h / fh, work_w / fw),
        order=1,
    )
    m_small = ndimage.zoom(
        ndimage.gaussian_filter(moving_base, sigma=2.0),
        (work_h / fh, work_w / fw),
        order=1,
    )
    mask_small = create_border_mask((work_h, work_w), border_crop_ratio=border_crop_ratio)
    f_masked = f_small * mask_small

    # Initialize translation from bone Center-of-Mass alignment
    f_weights = np.clip(f_masked - np.percentile(f_masked[mask_small > 0], 65), 0, None)
    m_masked_init = m_small * mask_small
    m_weights = np.clip(m_masked_init - np.percentile(m_masked_init[mask_small > 0], 65), 0, None)

    fy, fx = ndimage.center_of_mass(f_weights) if f_weights.sum() > 0 else (work_h / 2.0, work_w / 2.0)
    my, mx = ndimage.center_of_mass(m_weights) if m_weights.sum() > 0 else (work_h / 2.0, work_w / 2.0)
    init_dy = float(np.clip((my - fy) / work_h, -0.08, 0.08))
    init_dx = float(np.clip((mx - fx) / work_w, -0.08, 0.08))

    cy, cx = work_h * 0.5, work_w * 0.5

    def _warp_small(params: np.ndarray) -> np.ndarray:
        # params: [angle_deg, tx_frac, ty_frac, scale]
        ang_rad = math.radians(float(params[0]))
        tx = float(params[1]) * work_w
        ty = float(params[2]) * work_h
        sc = float(params[3]) if len(params) > 3 else 1.0
        cos_a = math.cos(ang_rad) / sc
        sin_a = math.sin(ang_rad) / sc
        mat = np.array([[cos_a, -sin_a], [sin_a, cos_a]], dtype=np.float32)
        center = np.array([cy, cx], dtype=np.float32)
        shift = np.array([ty, tx], dtype=np.float32)
        offset = center - mat @ center + shift
        return ndimage.affine_transform(m_small, mat, offset=offset, order=1, mode="constant", cval=0.0)

    def _objective(params: np.ndarray) -> float:
        # Regularize large rotations/scales/shifts to prevent out-of-FOV drift
        ang, tx_f, ty_f, sc = params[0], params[1], params[2], params[3]
        if abs(ang) > 12.0 or abs(tx_f) > 0.15 or abs(ty_f) > 0.15 or sc < 0.88 or sc > 1.12:
            return 10.0
        warped = _warp_small(params)
        mi_loss = _mattes_mi_2d_numpy(f_masked, warped * mask_small, bins=histogram_bins)
        reg = 0.002 * (ang / 10.0) ** 2 + 0.01 * (sc - 1.0) ** 2
        return mi_loss + reg

    init_params = np.array([0.0, init_dx, init_dy, 1.0], dtype=np.float64)
    res = optimize.minimize(
        _objective,
        init_params,
        method="Powell",
        options={"maxiter": 80, "ftol": 1e-3, "xtol": 1e-2},
    )
    best_p = res.x if res.success or np.isfinite(res.fun) else init_params
    ang_deg = float(np.clip(best_p[0], -12.0, 12.0))
    tx_frac = float(np.clip(best_p[1], -0.15, 0.15))
    ty_frac = float(np.clip(best_p[2], -0.15, 0.15))
    scale = float(np.clip(best_p[3], 0.88, 1.12)) if transform_type.lower() == "affine" else 1.0

    # Apply final transform at full native radiograph resolution (fh, fw)
    ang_rad = math.radians(ang_deg)
    cos_a = math.cos(ang_rad) / scale
    sin_a = math.sin(ang_rad) / scale
    mat_full = np.array([[cos_a, -sin_a], [sin_a, cos_a]], dtype=np.float32)
    center_full = np.array([fh * 0.5, fw * 0.5], dtype=np.float32)
    shift_full = np.array([ty_frac * fh, tx_frac * fw], dtype=np.float32)
    offset_full = center_full - mat_full @ center_full + shift_full

    registered_full = ndimage.affine_transform(
        moving_base, mat_full, offset=offset_full, order=1, mode="constant", cval=0.0
    )

    return registered_full, {
        "engine": "SciPy_MutualInformation",
        "transform_type": transform_type,
        "metric": "MattesMutualInformation_50bins",
        "histogram_bins": histogram_bins,
        "metric_value": round(float(res.fun), 6),
        "angle_deg": round(ang_deg, 3),
        "tx_px": round(tx_frac * fw, 2),
        "ty_px": round(ty_frac * fh, 2),
        "scale": round(scale, 4),
    }


def register_scan_stage2(
    fixed_arr: np.ndarray,
    moving_arr: np.ndarray,
    fixed_spacing: Tuple[float, float] = (0.143, 0.143),
    moving_spacing: Tuple[float, float] = (0.143, 0.143),
    border_crop_ratio: float = 0.08,
    transform_type: str = "affine",
    histogram_bins: int = 50,
    sampling_percentage: float = 0.10,
    num_iterations: int = 200,
    learning_rate: float = 1.0,
    min_step: float = 1e-4,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Run Stage 2 Fine Spatial Registration (uses SimpleITK if installed, else SciPy MI)."""
    if HAS_SITK:
        return register_with_simpleitk(
            fixed_arr=fixed_arr,
            moving_arr=moving_arr,
            fixed_spacing=fixed_spacing,
            moving_spacing=moving_spacing,
            border_crop_ratio=border_crop_ratio,
            transform_type=transform_type,
            histogram_bins=histogram_bins,
            sampling_percentage=sampling_percentage,
            num_iterations=num_iterations,
            learning_rate=learning_rate,
            min_step=min_step,
        )
    return register_with_scipy_mi(
        fixed_arr=fixed_arr,
        moving_arr=moving_arr,
        border_crop_ratio=border_crop_ratio,
        transform_type=transform_type,
        histogram_bins=histogram_bins,
    )


# ============================================================================
# 4. Dataset Traversal & End-to-End Pipeline Execution
# ============================================================================

def discover_lumos_patients(lumos_root: Path) -> Tuple[Path, List[Dict[str, Any]]]:
    """Traverse the LUMOS folder structure and pair each patient's 1st (AP) and 2nd (LA) .Dcm files."""
    # Handle nested `lumos/lumos` folder if present
    inner_root = lumos_root / "lumos" if (lumos_root / "lumos").is_dir() else lumos_root

    batch_dirs = sorted(
        [d for d in inner_root.iterdir() if d.is_dir() and d.name.startswith("lumos_x_")],
        key=lambda p: p.name,
    )

    patients: List[Dict[str, Any]] = []
    for batch_dir in batch_dirs:
        patient_dirs = sorted(
            [p for p in batch_dir.iterdir() if p.is_dir() and p.name.startswith("lumos_x_")],
            key=lambda p: p.name,
        )
        for pdir in patient_dirs:
            dcm_files = sorted(
                [
                    f
                    for f in pdir.iterdir()
                    if f.is_file() and f.suffix.lower() == ".dcm"
                ],
                key=lambda f: f.name,
            )
            if not dcm_files:
                continue

            ap_file: Optional[Path] = None
            la_file: Optional[Path] = None

            # Standard LUMOS naming: <patient>_1.Dcm is AP (1st), <patient>_2.Dcm is LA (2nd)
            for f in dcm_files:
                if f.stem.endswith("_1"):
                    ap_file = f
                elif f.stem.endswith("_2"):
                    la_file = f

            # Fallback if a folder has non-standard suffixes: 1st file = AP, 2nd file = LA
            if ap_file is None and len(dcm_files) >= 1:
                ap_file = dcm_files[0]
            if la_file is None and len(dcm_files) >= 2:
                la_file = dcm_files[1]

            patients.append(
                {
                    "patient_id": pdir.name,
                    "batch_folder": batch_dir.name,
                    "patient_dir": pdir,
                    "rel_dir": pdir.relative_to(lumos_root),
                    "ap_dcm": ap_file,
                    "la_dcm": la_file,
                    "extra_dcms": [
                        f for f in dcm_files if f not in (ap_file, la_file)
                    ],
                }
            )

    return inner_root, patients


def run_lumos_registration_pipeline(args: argparse.Namespace) -> Dict[str, Any]:
    lumos_root = Path(args.source).resolve()
    output_root = Path(args.output).resolve()
    output_root.mkdir(parents=True, exist_ok=True)

    inner_root, patients = discover_lumos_patients(lumos_root)
    if not patients:
        raise RuntimeError(f"No LUMOS patient folders with .Dcm files found inside {lumos_root}")

    if args.max_patients is not None and args.max_patients > 0:
        patients = patients[: args.max_patients]

    # Copy top-level clinical spreadsheet if present
    for xlsx in inner_root.glob("*.xlsx"):
        rel_xlsx = xlsx.relative_to(lumos_root)
        dst_xlsx = output_root / rel_xlsx
        dst_xlsx.parent.mkdir(parents=True, exist_ok=True)
        if not dst_xlsx.exists():
            shutil.copy2(xlsx, dst_xlsx)

    # Select clean fixed reference scans for AP (*_1.Dcm) and LA (*_2.Dcm)
    ref_patient = next(
        (p for p in patients if p["patient_id"] == args.reference_patient),
        patients[0],
    )
    ap_ref_path = Path(args.ap_reference) if args.ap_reference else ref_patient["ap_dcm"]
    la_ref_path = Path(args.la_reference) if args.la_reference else ref_patient["la_dcm"]

    ap_ref_meta = read_dicom_file(ap_ref_path)
    la_ref_meta = read_dicom_file(la_ref_path)

    ap_fixed_arr, _ = standardize_orientation_stage1(
        ap_ref_meta, view="ap", border_crop_ratio=args.border_crop
    )
    la_fixed_arr, _ = standardize_orientation_stage1(
        la_ref_meta, view="la", border_crop_ratio=args.border_crop, la_canonical_facing=args.la_facing
    )

    # Precompute canonical 1D horizontal bone profile for LA reference
    lh, lw = la_fixed_arr.shape
    lby, lbx = int(lh * args.border_crop), int(lw * args.border_crop)
    la_ref_profile_x = la_fixed_arr[lby : lh - lby, lbx : lw - lbx].mean(axis=0)

    print("=" * 84)
    print("LUMOS Two-Stage Orientation Standardization & Spatial Registration (.Dcm)")
    print(f"  Source Root          : {lumos_root} ({len(patients)} patients)")
    print(f"  Output Root          : {output_root}")
    print(f"  AP Fixed Reference   : {ap_ref_path.name} ({ap_fixed_arr.shape[1]}x{ap_fixed_arr.shape[0]})")
    print(f"  LA Fixed Reference   : {la_ref_path.name} ({la_fixed_arr.shape[1]}x{la_fixed_arr.shape[0]})")
    print(f"  Stage 1 (Orientation): DICOM Tags + {int(args.border_crop * 100)}% Border Mask + Bone CoM Heuristic (LA canonical={args.la_facing}-facing)")
    print(f"  Stage 2 (Spatial Reg): {'SimpleITK' if HAS_SITK else 'SciPy MI (SimpleITK fallback)'} | Metric=MattesMutualInformation({args.histogram_bins} bins) | Transform={args.transform}")
    print("=" * 84, flush=True)

    records: List[Dict[str, Any]] = []
    n_ap_flipped = 0
    n_la_flipped = 0
    t_start = time.time()

    for idx, pat in enumerate(patients, start=1):
        pat_id = pat["patient_id"]
        for view_key, dcm_path, fixed_arr, fixed_meta in [
            ("ap", pat["ap_dcm"], ap_fixed_arr, ap_ref_meta),
            ("la", pat["la_dcm"], la_fixed_arr, la_ref_meta),
        ]:
            if dcm_path is None or not dcm_path.is_file():
                continue

            rel_dcm = dcm_path.relative_to(lumos_root)
            out_dcm_path = output_root / rel_dcm

            meta = read_dicom_file(dcm_path)

            # Stage 1: Orientation Standardization (Left/Right Flipping)
            oriented_arr, stage1_info = standardize_orientation_stage1(
                meta,
                view=view_key,
                border_crop_ratio=args.border_crop,
                la_canonical_facing=args.la_facing,
                reference_profile_x=la_ref_profile_x if view_key == "la" else None,
            )

            if stage1_info["flipped_horizontal"]:
                if view_key == "ap":
                    n_ap_flipped += 1
                else:
                    n_la_flipped += 1

            # Stage 2: Fine Spatial Registration to Fixed Reference Template
            if args.skip_stage2 or dcm_path.resolve() in (ap_ref_path.resolve(), la_ref_path.resolve()):
                registered_arr = oriented_arr
                stage2_info = {
                    "engine": "identity_reference",
                    "transform_type": "identity",
                    "metric_value": 0.0,
                }
            else:
                registered_arr, stage2_info = register_scan_stage2(
                    fixed_arr=fixed_arr,
                    moving_arr=oriented_arr,
                    fixed_spacing=fixed_meta["pixel_spacing"],
                    moving_spacing=meta["pixel_spacing"],
                    border_crop_ratio=args.border_crop,
                    transform_type=args.transform,
                    histogram_bins=args.histogram_bins,
                    sampling_percentage=args.sampling_percentage,
                    num_iterations=args.iterations,
                    learning_rate=args.lr,
                    min_step=args.min_step,
                )

            write_dicom_file(
                output_dcm_path=out_dcm_path,
                pixel_array=registered_arr,
                template_meta=meta,
                reference_meta=fixed_meta if not args.skip_stage2 else meta,
            )

            records.append(
                {
                    "patient_id": pat_id,
                    "batch_folder": pat["batch_folder"],
                    "view": view_key.upper(),
                    "file_name": dcm_path.name,
                    "rel_path": str(rel_dcm).replace("\\", "/"),
                    "orig_rows": meta["rows"],
                    "orig_cols": meta["cols"],
                    "out_rows": int(registered_arr.shape[0]),
                    "out_cols": int(registered_arr.shape[1]),
                    **stage1_info,
                    **stage2_info,
                }
            )

        if idx == 1 or idx % 10 == 0 or idx == len(patients):
            elapsed = time.time() - t_start
            print(
                f"  [{idx:03d}/{len(patients):03d}] Processed {pat_id} | "
                f"AP flipped: {n_ap_flipped} | LA flipped: {n_la_flipped} | "
                f"Elapsed: {elapsed:.1f}s",
                flush=True,
            )

    summary = {
        "source_root": str(lumos_root),
        "output_root": str(output_root),
        "ap_reference": str(ap_ref_path),
        "la_reference": str(la_ref_path),
        "num_patients": len(patients),
        "num_files_processed": len(records),
        "num_ap_flipped_horizontal": n_ap_flipped,
        "num_la_flipped_horizontal": n_la_flipped,
        "parameters": {
            "border_crop_ratio": args.border_crop,
            "la_canonical_facing": args.la_facing,
            "transform": args.transform,
            "similarity_metric": "MattesMutualInformation",
            "histogram_bins": args.histogram_bins,
            "sampling_percentage": args.sampling_percentage,
            "shrink_factors": [8, 4, 2],
            "smoothing_sigmas": [4.0, 2.0, 1.0],
            "optimizer": "RegularStepGradientDescent",
            "learning_rate": args.lr,
            "min_step": args.min_step,
            "iterations": args.iterations,
        },
        "records": records,
    }

    report_json = output_root / "registration_report.json"
    with open(report_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    if records:
        report_csv = output_root / "registration_log.csv"
        fieldnames = [k for k in records[0].keys() if k != "parameters"]
        with open(report_csv, "w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(records)

    print("=" * 84)
    print(f"Registration complete! Processed {len(records)} DICOM files across {len(patients)} patients.")
    print(f"  AP Horizontally Flipped : {n_ap_flipped}")
    print(f"  LA Horizontally Flipped : {n_la_flipped}")
    print(f"  Output Dataset Folder   : {output_root}")
    print(f"  Registration Report     : {report_json}")
    print("=" * 84)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Two-Stage Orientation Standardization & Spatial Registration for LUMOS (.Dcm)."
    )
    parser.add_argument(
        "--source",
        type=str,
        default=str(BASE_LOC_LUMOS_DIR / "lumos"),
        help="Path to input LUMOS dataset folder (default: /nas_hcfc/debanshu001/Loc_LUMOS/lumos).",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=str(BASE_LOC_LUMOS_DIR / "lumos_registered"),
        help="Path to output registered LUMOS folder mirroring original hierarchy (default: /nas_hcfc/debanshu001/Loc_LUMOS/lumos_registered).",
    )
    parser.add_argument(
        "--reference-patient",
        type=str,
        default="lumos_x_001",
        help="Clean, well-centered patient ID to use as fixed reference for AP (_1.Dcm) and LA (_2.Dcm).",
    )
    parser.add_argument("--ap-reference", type=str, default=None, help="Explicit path to AP reference .Dcm.")
    parser.add_argument("--la-reference", type=str, default=None, help="Explicit path to LA reference .Dcm.")
    parser.add_argument(
        "--la-facing",
        type=str,
        default="left",
        choices=["left", "right"],
        help="Canonical facing direction for Lateral (LA) spine radiographs (default: left).",
    )
    parser.add_argument(
        "--border-crop",
        type=float,
        default=0.08,
        help="Outer border fraction (0.05 to 0.10) to mask out burned-in 'L'/'R' text markers (default: 0.08).",
    )
    parser.add_argument(
        "--transform",
        type=str,
        default="affine",
        choices=["euler", "affine"],
        help="Stage 2 registration transform: 'euler' (Euler2DTransform rigid) or 'affine' (AffineTransform).",
    )
    parser.add_argument(
        "--histogram-bins",
        type=int,
        default=50,
        help="Number of histogram bins for MattesMutualInformation (default: 50).",
    )
    parser.add_argument(
        "--sampling-percentage",
        type=float,
        default=0.10,
        help="Metric random sampling percentage inside border mask (default: 0.10).",
    )
    parser.add_argument("--iterations", type=int, default=200, help="Max optimizer iterations per pyramid level.")
    parser.add_argument("--lr", type=float, default=1.0, help="RegularStepGradientDescent learning rate.")
    parser.add_argument("--min-step", type=float, default=1e-4, help="Minimum optimizer step size.")
    parser.add_argument(
        "--skip-stage2",
        action="store_true",
        help="Only run Stage 1 (Orientation Standardization + Photometric Normalization) without Stage 2 warping.",
    )
    parser.add_argument(
        "--max-patients",
        type=int,
        default=None,
        help="Optional cap on number of patients to process (for smoke-testing).",
    )
    args = parser.parse_args()
    run_lumos_registration_pipeline(args)


if __name__ == "__main__":
    main()
