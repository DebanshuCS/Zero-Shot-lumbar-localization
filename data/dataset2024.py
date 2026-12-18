"""
Dataset & CSV Ground-Truth Parser for BUU-LSPINE / dataset2024 (AP & LA / LAT views).

Ground Truth Arrangement (per Table 4 of BUU-LSPINE):
- Each image (e.g. `0001-F-037Y0.jpg` in AP, `0001-F-037Y1.jpg` in LA) has a paired `.csv` file.
- Each row in the CSV has: `x1, y1, x2, y2, class` corresponding to:
    Row 0: L1a  -> (x1, y1) = L1a,1 (L1 top left),    (x2, y2) = L1a,2 (L1 top right)
    Row 1: L1b  -> (x1, y1) = L1b,1 (L1 bottom left), (x2, y2) = L1b,2 (L1 bottom right)
    Row 2: L2a  -> (x1, y1) = L2a,1 (L2 top left),    (x2, y2) = L2a,2 (L2 top right)
    Row 3: L2b  -> (x1, y1) = L2b,1 (L2 bottom left), (x2, y2) = L2b,2 (L2 bottom right)
    Row 4: L3a  -> (x1, y1) = L3a,1 (L3 top left),    (x2, y2) = L3a,2 (L3 top right)
    Row 5: L3b  -> (x1, y1) = L3b,1 (L3 bottom left), (x2, y2) = L3b,2 (L3 bottom right)
    Row 6: L4a  -> (x1, y1) = L4a,1 (L4 top left),    (x2, y2) = L4a,2 (L4 top right)
    Row 7: L4b  -> (x1, y1) = L4b,1 (L4 bottom left), (x2, y2) = L4b,2 (L4 bottom right)
    Row 8+: L5a, L5b, S1a -> Ignored (we keep ONLY L1a, L1b, L2a, L2b, L3a, L3b, L4a, L4b).
"""

import csv
import json
import math
import os
import random
from pathlib import Path, PureWindowsPath
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch
from PIL import Image, ImageEnhance
from torch.utils.data import DataLoader, Dataset
import torchvision.transforms.functional as TF

from configs.default_config import LANDMARK_NAMES, LINE_NAMES, NUM_LANDMARKS
from data.preprocessing import RadiographPreprocessor
from dsntnn import pixel_to_normalized_coordinates


IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def parse_buu_csv_l1_to_l4(csv_path: Union[str, Path]) -> Tuple[np.ndarray, Dict[str, List[float]]]:
    """Read a CSV annotation file and keep ONLY vertebral coordinates for:
    L1a, L1b, L2a, L2b, L3a, L3b, L4a, L4b.

    Supports both:
      1) Standard headerless BUU-LSPINE CSV files where rows 0..7 are L1a..L4b
         with columns: `x1, y1, x2, y2[, class]`
      2) CSV files with an explicit `Line` name column (`L1a`, `L1b`, ..., `L4b`)

    Args:
        csv_path: Path to the `.csv` ground-truth annotation file.

    Returns:
        coords_16x2: float32 numpy array of shape (16, 2) ordered as:
            [L1a_p1, L1a_p2, L1b_p1, L1b_p2, ..., L4b_p1, L4b_p2]
            where each point is (x, y) in original image pixel coordinates.
        lines_dict: Dictionary mapping each kept line ('L1a'..'L4b') to [x1, y1, x2, y2].
    """
    csv_path = Path(csv_path)
    if not csv_path.is_file():
        raise FileNotFoundError(f"Annotation CSV not found: {csv_path}")

    raw_rows: List[List[str]] = []
    with open(csv_path, mode="r", encoding="utf-8-sig", newline="") as f:
        reader = csv.reader(f)
        for row in reader:
            cleaned = [c.strip() for c in row if c.strip() != ""]
            if cleaned:
                raw_rows.append(cleaned)

    target_lines_set = set(LINE_NAMES)
    named_rows: Dict[str, List[float]] = {}
    numeric_rows: List[List[float]] = []

    for row in raw_rows:
        # Check if first column is a line label like 'L1a' or header 'Line'
        first_token = row[0]
        if first_token.lower() in ("line", "label", "vertebra"):
            continue
        if first_token in target_lines_set:
            vals = [float(x) for x in row[1:5]]
            named_rows[first_token] = vals
        elif first_token in ("L5a", "L5b", "S1a", "S1b"):
            # Explicitly ignore L5a, L5b, S1a
            continue
        else:
            try:
                vals = [float(x) for x in row[:4]]
                numeric_rows.append(vals)
            except ValueError:
                continue

    lines_dict: Dict[str, List[float]] = {}
    if len(named_rows) == len(LINE_NAMES):
        for line_name in LINE_NAMES:
            lines_dict[line_name] = named_rows[line_name]
    else:
        if len(numeric_rows) < len(LINE_NAMES):
            raise ValueError(
                f"CSV {csv_path} has only {len(numeric_rows)} numeric rows; "
                f"expected at least 8 rows for {LINE_NAMES}."
            )
        # Keep ONLY the first 8 rows: L1a, L1b, L2a, L2b, L3a, L3b, L4a, L4b
        for idx, line_name in enumerate(LINE_NAMES):
            lines_dict[line_name] = numeric_rows[idx][:4]

    # Build (16, 2) coordinate array: for each line, point 1 is (x1, y1), point 2 is (x2, y2)
    keypoints: List[List[float]] = []
    for line_name in LINE_NAMES:
        x1, y1, x2, y2 = lines_dict[line_name]
        keypoints.append([x1, y1])
        keypoints.append([x2, y2])

    coords_16x2 = np.asarray(keypoints, dtype=np.float32)
    assert coords_16x2.shape == (NUM_LANDMARKS, 2)
    return coords_16x2, lines_dict


def resolve_view_folder(dataset_root: Union[str, Path], view: str) -> Path:
    """Resolve the AP or LA/LAT folder inside dataset2024."""
    root = Path(dataset_root)
    view_norm = view.strip().upper()
    if view_norm in ("LA", "LAT", "LATERAL"):
        candidates = ["LA", "LAT", "la", "lat"]
    elif view_norm in ("AP", "ANTEROPOSTERIOR"):
        candidates = ["AP", "ap"]
    else:
        raise ValueError(f"Unsupported view '{view}'. Choose 'ap' or 'la' (or 'lat').")

    for cand in candidates:
        cand_path = root / cand
        if cand_path.is_dir():
            return cand_path

    # If dataset_root is already the view folder itself
    if root.name.upper() in ("AP", "LA", "LAT") and root.is_dir():
        return root

    raise FileNotFoundError(
        f"Could not find view folder for view='{view}' inside {root}. "
        f"Checked: {candidates}"
    )


def discover_view_samples(
    dataset_root: Union[str, Path],
    view: str,
) -> List[Dict[str, str]]:
    """Scan the AP or LA folder for paired (.jpg/.png, .csv) samples."""
    view_dir = resolve_view_folder(dataset_root, view)
    img_extensions = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}

    image_files = sorted(
        [
            p
            for p in view_dir.iterdir()
            if p.is_file() and p.suffix.lower() in img_extensions
        ],
        key=lambda x: x.name,
    )

    samples: List[Dict[str, str]] = []
    for img_path in image_files:
        csv_path = img_path.with_suffix(".csv")
        if csv_path.is_file():
            samples.append(
                {
                    "id": img_path.stem,
                    "image_path": str(img_path.resolve()),
                    "csv_path": str(csv_path.resolve()),
                    "view": "la" if view.strip().lower() in ("la", "lat") else "ap",
                }
            )
    if not samples:
        raise RuntimeError(f"No paired image + CSV files found in {view_dir}")
    return samples


def split_samples(
    samples: List[Dict[str, str]],
    val_ratio: float = 0.10,
    test_ratio: float = 0.10,
    seed: int = 42,
) -> Dict[str, List[Dict[str, str]]]:
    """Deterministically split samples into train, val, and test subsets."""
    rng = random.Random(seed)
    indices = list(range(len(samples)))
    rng.shuffle(indices)

    n_total = len(samples)
    n_test = int(round(n_total * test_ratio))
    n_val = int(round(n_total * val_ratio))
    n_train = n_total - n_val - n_test

    train_idx = sorted(indices[:n_train])
    val_idx = sorted(indices[n_train : n_train + n_val])
    test_idx = sorted(indices[n_train + n_val :])

    return {
        "train": [samples[i] for i in train_idx],
        "val": [samples[i] for i in val_idx],
        "test": [samples[i] for i in test_idx],
    }


class LumbarDataset2024(Dataset):
    """PyTorch Dataset for Lumbar Spine Coordinate Regression (L1a-L4b = 16 landmarks)."""

    def __init__(
        self,
        samples: Sequence[Dict[str, Any]],
        image_size: Tuple[int, int] = (512, 512),  # (H, W)
        is_train: bool = True,
        use_augmentation: bool = True,
        preprocessor: Optional[RadiographPreprocessor] = None,
    ) -> None:
        super().__init__()
        self.samples = list(samples)
        self.image_size = (int(image_size[0]), int(image_size[1]))  # (H, W)
        self.is_train = is_train
        self.use_augmentation = is_train and use_augmentation
        self.preprocessor = preprocessor or RadiographPreprocessor(mode="clahe")

    def __len__(self) -> int:
        return len(self.samples)

    def _apply_augmentations(
        self, img: Image.Image, coords_px: np.ndarray
    ) -> Tuple[Image.Image, np.ndarray]:
        """Apply radiograph-safe photometric & geometric augmentations.

        Note: Horizontal flip is intentionally avoided or not applied blindly because
        in LA view it flips anterior/posterior orientation and in AP view it swaps
        left/right endpoints (x1 vs x2). Instead we apply:
          - Random brightness & contrast adjustment (simulating X-ray exposure variance)
          - Random small rotation (-8 to +8 deg), scaling (0.92 to 1.08), and translation
            around the image center, updating exact landmark coordinates.
        """
        w, h = img.size
        coords = coords_px.copy()

        # 1. Photometric augmentations (X-ray exposure & contrast)
        if random.random() < 0.7:
            b_factor = random.uniform(0.85, 1.15)
            img = ImageEnhance.Brightness(img).enhance(b_factor)
        if random.random() < 0.7:
            c_factor = random.uniform(0.85, 1.20)
            img = ImageEnhance.Contrast(img).enhance(c_factor)

        # 2. Geometric affine augmentation (scale + rotation + translation)
        if random.random() < 0.8:
            angle = random.uniform(-7.5, 7.5)
            scale = random.uniform(0.92, 1.08)
            tx = random.uniform(-0.04, 0.04) * w
            ty = random.uniform(-0.04, 0.04) * h

            cx, cy = w * 0.5, h * 0.5
            rad = math.radians(angle)
            cos_a = math.cos(rad) * scale
            sin_a = math.sin(rad) * scale

            # Transform coordinates around image center (cx, cy) + translation (tx, ty)
            dx = coords[:, 0] - cx
            dy = coords[:, 1] - cy
            new_x = cos_a * dx - sin_a * dy + cx + tx
            new_y = sin_a * dx + cos_a * dy + cy + ty
            new_coords = np.stack([new_x, new_y], axis=-1)

            # Only accept geometric transform if all 16 landmarks stay inside image bounds
            margin = 4.0
            if (
                np.all(new_coords[:, 0] >= margin)
                and np.all(new_coords[:, 0] < w - margin)
                and np.all(new_coords[:, 1] >= margin)
                and np.all(new_coords[:, 1] < h - margin)
            ):
                img = TF.affine(
                    img,
                    angle=angle,
                    translate=[tx, ty],
                    scale=scale,
                    shear=[0.0, 0.0],
                    interpolation=TF.InterpolationMode.BILINEAR,
                    fill=0,
                )
                coords = new_coords.astype(np.float32)

        return img, coords

    def __getitem__(self, index: int) -> Dict[str, Any]:
        sample = self.samples[index]
        img_path = sample["image_path"]
        csv_path = sample["csv_path"]

        # Load image as 3-channel RGB (radiographs are grayscale converted to 3ch for pretrained CNNs)
        with Image.open(img_path) as raw_img:
            img = raw_img.convert("RGB")
            orig_w, orig_h = img.size

        # Parse L1a..L4b ground truth coordinates: (16, 2) in original pixel coordinates
        if "coords" in sample and sample["coords"] is not None:
            orig_coords = np.asarray(sample["coords"], dtype=np.float32)
        else:
            orig_coords, _ = parse_buu_csv_l1_to_l4(csv_path)

        # Resize image and scale coordinates to target network input size (target_h, target_w)
        target_h, target_w = self.image_size
        scale_x = float(target_w) / float(orig_w)
        scale_y = float(target_h) / float(orig_h)

        img_resized = img.resize((target_w, target_h), resample=Image.BILINEAR)
        # Apply deterministic radiographic preprocessing (Intensity clipping, CLAHE, etc.)
        img_resized = self.preprocessor(img_resized)
        resized_coords = orig_coords.copy()
        resized_coords[:, 0] *= scale_x
        resized_coords[:, 1] *= scale_y

        if self.use_augmentation:
            img_resized, resized_coords = self._apply_augmentations(
                img_resized, resized_coords
            )

        # Convert PIL image to normalized tensor (3, H, W)
        img_tensor = TF.to_tensor(img_resized)
        img_tensor = TF.normalize(img_tensor, mean=IMAGENET_MEAN, std=IMAGENET_STD)

        # Convert resized pixel coordinates to DSNT normalized coordinates in [-1, 1]
        resized_coords_t = torch.from_numpy(resized_coords).float()
        norm_coords_t = pixel_to_normalized_coordinates(
            resized_coords_t, size=(target_h, target_w)
        )

        # Also recompute effective original-scale coordinates (for augmented or unaugmented samples)
        eff_orig_coords = resized_coords.copy()
        eff_orig_coords[:, 0] /= scale_x
        eff_orig_coords[:, 1] /= scale_y

        return {
            "image": img_tensor,
            "target_norm": norm_coords_t,                         # (16, 2) in [-1, 1]
            "target_resized_px": resized_coords_t,                # (16, 2) in [0, W-1]x[0, H-1]
            "target_orig_px": torch.from_numpy(eff_orig_coords).float(),  # (16, 2) in orig px
            "orig_size": torch.tensor([orig_h, orig_w], dtype=torch.long),  # (H_orig, W_orig)
            "image_id": sample.get("id", Path(img_path).stem),
            "image_path": img_path,
        }


def _rebase_sample_paths(
    sample: Dict[str, Any], view_dir: Path
) -> Dict[str, Any]:
    """Ensure sample image_path and csv_path point to existing files inside view_dir.
    Handles cross-platform path migration (e.g. Windows C:\\... to /nas_hcfc/debanshu001/Loc_LUMOS/...).
    """
    updated = dict(sample)
    sample_id = updated.get("id", "")

    raw_img = str(updated.get("image_path", ""))
    img_path = Path(raw_img)
    if not img_path.is_file():
        img_name = PureWindowsPath(raw_img).name if "\\" in raw_img else Path(raw_img).name
        if not img_name and sample_id:
            img_name = f"{sample_id}.jpg"
        cand_img = view_dir / img_name
        if cand_img.is_file():
            img_path = cand_img.resolve()
        elif sample_id:
            for ext in (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"):
                alt = view_dir / f"{sample_id}{ext}"
                if alt.is_file():
                    img_path = alt.resolve()
                    break
    updated["image_path"] = str(img_path)

    raw_csv = str(updated.get("csv_path", ""))
    csv_path = Path(raw_csv)
    if not csv_path.is_file():
        csv_name = PureWindowsPath(raw_csv).name if "\\" in raw_csv else Path(raw_csv).name
        if not csv_name and sample_id:
            csv_name = f"{sample_id}.csv"
        cand_csv = view_dir / csv_name
        if cand_csv.is_file():
            csv_path = cand_csv.resolve()
    updated["csv_path"] = str(csv_path)

    return updated


def build_dataloaders(
    dataset_root: Union[str, Path],
    view: str = "la",
    image_size: Tuple[int, int] = (512, 512),
    batch_size: int = 8,
    val_ratio: float = 0.10,
    test_ratio: float = 0.10,
    num_workers: int = 2,
    seed: int = 42,
    splits_dir: Optional[Union[str, Path]] = None,
    max_samples: Optional[int] = None,
    preprocessor: Optional[RadiographPreprocessor] = None,
) -> Tuple[DataLoader, DataLoader, DataLoader, Dict[str, List[Dict[str, Any]]]]:
    """Build train, val, and test DataLoaders for AP or LA view."""
    view_key = "la" if view.strip().lower() in ("la", "lat") else "ap"
    active_preprocessor = preprocessor or RadiographPreprocessor(mode="clahe")
    view_dir = resolve_view_folder(dataset_root, view=view_key)

    splits: Optional[Dict[str, List[Dict[str, Any]]]] = None
    if splits_dir is not None:
        split_file = Path(splits_dir) / f"{view_key}_splits.json"
        if split_file.is_file():
            with open(split_file, "r", encoding="utf-8") as f:
                raw_splits = json.load(f)
            splits = {
                split_name: [_rebase_sample_paths(s, view_dir) for s in items]
                for split_name, items in raw_splits.items()
            }

    if splits is None:
        all_samples = discover_view_samples(dataset_root, view=view_key)
        splits = split_samples(
            all_samples, val_ratio=val_ratio, test_ratio=test_ratio, seed=seed
        )

    if max_samples is not None and max_samples > 0:
        splits = {
            k: v[: max(1, min(len(v), max_samples))] for k, v in splits.items()
        }

    train_ds = LumbarDataset2024(
        splits["train"],
        image_size=image_size,
        is_train=True,
        use_augmentation=True,
        preprocessor=active_preprocessor,
    )
    val_ds = LumbarDataset2024(
        splits["val"],
        image_size=image_size,
        is_train=False,
        use_augmentation=False,
        preprocessor=active_preprocessor,
    )
    test_ds = LumbarDataset2024(
        splits["test"],
        image_size=image_size,
        is_train=False,
        use_augmentation=False,
        preprocessor=active_preprocessor,
    )

    pin_memory = torch.cuda.is_available()
    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=False,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )

    return train_loader, val_loader, test_loader, splits
