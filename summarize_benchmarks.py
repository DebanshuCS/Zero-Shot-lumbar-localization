"""
Aggregate Test Metrics Across All Trained Backbone + FPN + DSNT Models (AP & LA Views).

Reads `runs/dataset2024_<view>_<arch>_fpn_dsnt/test_metrics.json` and writes:
  - `runs/benchmark_leaderboard.csv`
  - `runs/benchmark_leaderboard.json`
  - Prints a formatted comparison table to stdout.
"""

import csv
import json
from pathlib import Path
from typing import Any, Dict, List

from configs.default_config import DEFAULT_RUNS_DIR
from models.backbones import ALL_PROPOSED_MODELS


def main() -> None:
    runs_dir = Path(DEFAULT_RUNS_DIR)
    rows: List[Dict[str, Any]] = []

    for arch in ALL_PROPOSED_MODELS:
        for view in ("ap", "la"):
            run_folder = runs_dir / f"dataset2024_{view}_{arch}_fpn_dsnt"
            metrics_file = run_folder / "test_metrics.json"
            if not metrics_file.is_file():
                metrics_file = run_folder / "eval_test_report.json"
            if not metrics_file.is_file():
                continue

            with open(metrics_file, "r", encoding="utf-8") as f:
                m = json.load(f)

            sdr = m.get("accuracy_sdr_normalized", {})
            pck = m.get("accuracy_pck_orig_px", {})
            rows.append(
                {
                    "arch": m.get("arch", arch),
                    "view": m.get("view", view).upper(),
                    "best_epoch": m.get("best_epoch", ""),
                    "num_samples": m.get("num_samples", 200),
                    "val_mre": round(float(m.get("val_mre", 0.0)), 6),
                    "mre_orig_px": round(float(m.get("mre_orig_px", 0.0)), 2),
                    "std_orig_px": round(float(m.get("std_orig_px", 0.0)), 2),
                    "median_orig_px": round(float(m.get("median_orig_px", 0.0)), 2),
                    "endplate_angle_mae_deg": round(float(m.get("endplate_angle_mae_deg", 0.0)), 2),
                    "SDR@0.5%": round(float(sdr.get("SDR@0.5%", 0.0)), 2),
                    "SDR@1.0%": round(float(sdr.get("SDR@1.0%", 0.0)), 2),
                    "SDR@1.5%": round(float(sdr.get("SDR@1.5%", 0.0)), 2),
                    "SDR@2.0%": round(float(sdr.get("SDR@2.0%", 0.0)), 2),
                    "SDR@3.0%": round(float(sdr.get("SDR@3.0%", 0.0)), 2),
                    "PCK@10px": round(float(pck.get("PCK@10px", 0.0)), 2),
                    "PCK@20px": round(float(pck.get("PCK@20px", 0.0)), 2),
                    "PCK@30px": round(float(pck.get("PCK@30px", 0.0)), 2),
                    "PCK@40px": round(float(pck.get("PCK@40px", 0.0)), 2),
                }
            )

    if not rows:
        print("No completed test_metrics.json files found yet in:", runs_dir)
        return

    out_json = runs_dir / "benchmark_leaderboard.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(rows, f, indent=2)

    out_csv = runs_dir / "benchmark_leaderboard.csv"
    with open(out_csv, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    print("\n" + "=" * 105)
    print(f"{'Model Architecture':<20} | {'View':<4} | {'BestEp':<6} | {'Val MRE [0,1]':<13} | {'Orig Px MRE':<16} | {'SDR@2.0%':<9} | {'PCK@20px':<9} | {'Angle MAE'}")
    print("-" * 105)
    for r in rows:
        px_str = f"{r['mre_orig_px']:.2f}±{r['std_orig_px']:.1f}px"
        print(
            f"{r['arch']:<20} | {r['view']:<4} | {str(r['best_epoch']):<6} | "
            f"{r['val_mre']:<13.6f} | {px_str:<16} | "
            f"{r['SDR@2.0%']:>7.2f}% | {r['PCK@20px']:>7.2f}% | {r['endplate_angle_mae_deg']:>6.2f}°"
        )
    print("=" * 105)
    print(f"Saved leaderboard to:\n  - {out_csv}\n  - {out_json}\n")


if __name__ == "__main__":
    main()
