"""
Pure-Python Ground-Truth CSV Parser & Splitter for BUU-LSPINE / dataset2024 (AP & LA views).

Reads each CSV annotation file and keeps ONLY vertebral coordinate annotations for:
  - L1a, L1b
  - L2a, L2b
  - L3a, L3b
  - L4a, L4b
"""

import csv
import random
from pathlib import Path
from typing import Dict, List, Tuple, Union

from configs.default_config import LINE_NAMES, NUM_LANDMARKS


def parse_buu_csv_l1_to_l4_list(
    csv_path: Union[str, Path],
) -> Tuple[List[List[float]], Dict[str, List[float]]]:
    """Read a CSV annotation file and keep ONLY vertebral coordinates for L1a..L4b.

    Returns:
        keypoints_16x2: List of 16 [x, y] coordinate pairs ordered as:
            [L1a_p1, L1a_p2, L1b_p1, L1b_p2, ..., L4b_p1, L4b_p2]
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
        first_token = row[0]
        if first_token.lower() in ("line", "label", "vertebra"):
            continue
        if first_token in target_lines_set:
            vals = [float(x) for x in row[1:5]]
            named_rows[first_token] = vals
        elif first_token in ("L5a", "L5b", "S1a", "S1b"):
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
        for idx, line_name in enumerate(LINE_NAMES):
            lines_dict[line_name] = numeric_rows[idx][:4]

    keypoints: List[List[float]] = []
    for line_name in LINE_NAMES:
        x1, y1, x2, y2 = lines_dict[line_name]
        keypoints.append([x1, y1])
        keypoints.append([x2, y2])

    assert len(keypoints) == NUM_LANDMARKS
    return keypoints, lines_dict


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
    samples: List[Dict],
    val_ratio: float = 0.10,
    test_ratio: float = 0.10,
    seed: int = 42,
) -> Dict[str, List[Dict]]:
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
