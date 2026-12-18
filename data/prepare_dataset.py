"""
Prepare & Verify BUU-LSPINE / dataset2024 Annotations for AP and LA (LAT) views.

1. Reads each CSV annotation file in `dataset/AP` (~2,000 images) and `dataset/LA` (~2,000 images).
2. Keeps ONLY vertebral coordinate annotations for:
   - L1a, L1b
   - L2a, L2b
   - L3a, L3b
   - L4a, L4b
   (Excludes L5a, L5b, S1a and unused class labels).
3. Saves filtered 8-line CSVs & JSON summaries + deterministic Train/Val/Test splits
   into `prepared_annotations/` and `splits/`.
"""

import argparse
import csv
import json
import sys
from pathlib import Path

# Ensure package root is on sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from configs.default_config import (
    DEFAULT_DATASET_ROOT,
    DEFAULT_PREPARED_ANNOTATIONS_DIR,
    DEFAULT_SPLITS_DIR,
    LANDMARK_NAMES,
    LINE_NAMES,
)
from data.csv_parser import (
    discover_view_samples,
    parse_buu_csv_l1_to_l4_list,
    split_samples,
)


def prepare_view(
    dataset_root: Path,
    view: str,
    output_dir: Path,
    splits_dir: Path,
    val_ratio: float = 0.10,
    test_ratio: float = 0.10,
    seed: int = 42,
    export_filtered_csvs: bool = True,
) -> dict:
    view_key = "la" if view.strip().lower() in ("la", "lat") else "ap"
    view_upper = view_key.upper()
    samples = discover_view_samples(dataset_root, view=view_key)

    filtered_csv_dir = output_dir / view_upper
    if export_filtered_csvs:
        filtered_csv_dir.mkdir(parents=True, exist_ok=True)
    splits_dir.mkdir(parents=True, exist_ok=True)

    verified_samples = []
    skipped = []

    for item in samples:
        csv_path = Path(item["csv_path"])
        try:
            coords_16x2, lines_dict = parse_buu_csv_l1_to_l4_list(csv_path)
        except Exception as exc:
            skipped.append({"id": item["id"], "error": str(exc)})
            continue

        if export_filtered_csvs:
            out_csv = filtered_csv_dir / f"{item['id']}.csv"
            with open(out_csv, "w", encoding="utf-8", newline="") as f:
                writer = csv.writer(f)
                writer.writerow(["Line", "x1", "y1", "x2", "y2"])
                for line_name in LINE_NAMES:
                    x1, y1, x2, y2 = lines_dict[line_name]
                    writer.writerow([line_name, x1, y1, x2, y2])

        verified_samples.append(
            {
                "id": item["id"],
                "view": view_key,
                "image_path": item["image_path"],
                "csv_path": item["csv_path"],
                "lines": lines_dict,
                "coords": coords_16x2,
            }
        )

    splits = split_samples(
        verified_samples, val_ratio=val_ratio, test_ratio=test_ratio, seed=seed
    )

    split_path = splits_dir / f"{view_key}_splits.json"
    with open(split_path, "w", encoding="utf-8") as f:
        json.dump(splits, f, indent=2)

    summary = {
        "view": view_upper,
        "kept_lines": LINE_NAMES,
        "landmark_names": LANDMARK_NAMES,
        "num_landmarks": len(LANDMARK_NAMES),
        "total_discovered": len(samples),
        "total_verified": len(verified_samples),
        "num_train": len(splits["train"]),
        "num_val": len(splits["val"]),
        "num_test": len(splits["test"]),
        "num_skipped": len(skipped),
        "split_file": str(split_path),
        "filtered_csv_dir": str(filtered_csv_dir) if export_filtered_csvs else None,
    }
    print(
        f"[{view_upper}] Verified {len(verified_samples)}/{len(samples)} pairs "
        f"(Train: {len(splits['train'])}, Val: {len(splits['val'])}, Test: {len(splits['test'])}) "
        f"-> {split_path}"
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Prepare dataset2024 AP & LA CSV annotations (keeping ONLY L1a..L4b)."
    )
    parser.add_argument(
        "--dataset-root",
        type=str,
        default=str(DEFAULT_DATASET_ROOT),
        help="Path to dataset2024 folder containing AP and LA directories.",
    )
    parser.add_argument(
        "--views",
        nargs="+",
        default=["ap", "la"],
        choices=["ap", "la", "lat"],
        help="Views to prepare (default: ap la).",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=str(DEFAULT_PREPARED_ANNOTATIONS_DIR),
        help="Directory to write filtered L1a-L4b CSV files.",
    )
    parser.add_argument(
        "--splits-dir",
        type=str,
        default=str(DEFAULT_SPLITS_DIR),
        help="Directory to write deterministic train/val/test split JSON manifests.",
    )
    parser.add_argument("--val-ratio", type=float, default=0.10)
    parser.add_argument("--test-ratio", type=float, default=0.10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--no-export-csvs",
        action="store_true",
        help="Only create JSON split manifests without writing individual filtered CSV files.",
    )
    args = parser.parse_args()

    dataset_root = Path(args.dataset_root).resolve()
    output_dir = Path(args.output_dir).resolve()
    splits_dir = Path(args.splits_dir).resolve()

    report = {}
    for v in args.views:
        report[v] = prepare_view(
            dataset_root=dataset_root,
            view=v,
            output_dir=output_dir,
            splits_dir=splits_dir,
            val_ratio=args.val_ratio,
            test_ratio=args.test_ratio,
            seed=args.seed,
            export_filtered_csvs=not args.no_export_csvs,
        )

    summary_file = splits_dir / "dataset_preparation_summary.json"
    with open(summary_file, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(f"Saved preparation summary to: {summary_file}")


if __name__ == "__main__":
    main()
