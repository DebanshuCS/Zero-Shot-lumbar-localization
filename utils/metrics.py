"""
Evaluation Metrics for Lumbar Spine Landmark Localization (L1a-L4b = 16 Landmarks).

Computes:
  1. Mean Radial Error (MRE):
     - `val_mre` (Normalized [0, 1] radial error, matching `report.json` convention)
     - `mre_dsnt_norm` (Normalized [-1, 1] Euclidean radial error)
     - `mre_orig_px`, `std_orig_px`, `median_orig_px` (Original radiograph pixel space)
     - `mre_resized_px` (Resized network input pixel space)
  2. Localization Accuracy — SDR (Successful Detection Rate) / PCK (Percentage of Correct Keypoints):
     - Normalized resolution-independent thresholds: SDR@0.5%, SDR@1.0%, SDR@1.5%, SDR@2.0%, SDR@3.0%
     - Original pixel thresholds: PCK@10px, PCK@20px, PCK@30px, PCK@40px
  3. Clinical Endplate Line Orientation Error:
     - Mean Absolute Angular Error (degrees) across the 8 vertebral lines (L1a..L4b)
  4. Per-Vertebra (L1, L2, L3, L4), Per-Line (L1a..L4b), and Per-Landmark Breakdown.
"""

from typing import Any, Dict, List, Tuple
import numpy as np
import torch

from configs.default_config import (
    LANDMARK_BUU_LABELS,
    LANDMARK_NAMES,
    LINE_NAMES,
    NUM_LANDMARKS,
    VERTEBRA_GROUPS,
)
from dsntnn import normalized_to_pixel_coordinates


def compute_batch_errors(
    pred_norm: torch.Tensor,
    target_norm: torch.Tensor,
    orig_sizes: torch.Tensor,
    input_size: Tuple[int, int] = (512, 512),
) -> Dict[str, np.ndarray]:
    """Compute per-sample, per-landmark radial errors in normalized, resized-px, and orig-px spaces."""
    pred_n = pred_norm.detach().cpu()
    targ_n = target_norm.detach().cpu()
    orig_sz = orig_sizes.detach().cpu()

    # 1. Normalized [-1, 1] and [0, 1] radial error: shape (B, 16)
    err_norm_dsnt = torch.norm(pred_n - targ_n, p=2, dim=-1).numpy()
    err_norm_01 = 0.5 * err_norm_dsnt

    # 2. Resized input pixel radial error: shape (B, 16)
    pred_res_px = normalized_to_pixel_coordinates(pred_n, size=input_size)
    targ_res_px = normalized_to_pixel_coordinates(targ_n, size=input_size)
    err_res_px = torch.norm(pred_res_px - targ_res_px, p=2, dim=-1).numpy()

    # 3. Original pixel radial error & endplate line angular error
    bsz = pred_n.size(0)
    err_orig_px = np.zeros((bsz, NUM_LANDMARKS), dtype=np.float32)
    angle_err_deg = np.zeros((bsz, len(LINE_NAMES)), dtype=np.float32)

    for b in range(bsz):
        h_orig = int(orig_sz[b, 0].item())
        w_orig = int(orig_sz[b, 1].item())
        p_orig = normalized_to_pixel_coordinates(pred_n[b], size=(h_orig, w_orig)).numpy()
        t_orig = normalized_to_pixel_coordinates(targ_n[b], size=(h_orig, w_orig)).numpy()
        err_orig_px[b] = np.linalg.norm(p_orig - t_orig, axis=-1)

        # Compute angular error (in degrees) for each of the 8 lines L1a..L4b
        for line_idx in range(len(LINE_NAMES)):
            i1, i2 = 2 * line_idx, 2 * line_idx + 1
            pred_dx = p_orig[i2, 0] - p_orig[i1, 0]
            pred_dy = p_orig[i2, 1] - p_orig[i1, 1]
            targ_dx = t_orig[i2, 0] - t_orig[i1, 0]
            targ_dy = t_orig[i2, 1] - t_orig[i1, 1]

            pred_ang = np.degrees(np.arctan2(pred_dy, pred_dx))
            targ_ang = np.degrees(np.arctan2(targ_dy, targ_dx))
            diff = abs(pred_ang - targ_ang) % 360.0
            if diff > 180.0:
                diff = 360.0 - diff
            angle_err_deg[b, line_idx] = diff

    return {
        "err_norm_01": err_norm_01,
        "err_norm_dsnt": err_norm_dsnt,
        "err_res_px": err_res_px,
        "err_orig_px": err_orig_px,
        "angle_err_deg": angle_err_deg,
    }


class LandmarkEvaluator:
    """Accumulates predictions across batches and produces a comprehensive evaluation report."""

    def __init__(self, input_size: Tuple[int, int] = (512, 512)) -> None:
        self.input_size = input_size
        self.reset()

    def reset(self) -> None:
        self.err_norm_01_list: List[np.ndarray] = []
        self.err_norm_dsnt_list: List[np.ndarray] = []
        self.err_res_px_list: List[np.ndarray] = []
        self.err_orig_px_list: List[np.ndarray] = []
        self.angle_err_deg_list: List[np.ndarray] = []

    def update(
        self,
        pred_norm: torch.Tensor,
        target_norm: torch.Tensor,
        orig_sizes: torch.Tensor,
    ) -> None:
        batch_stats = compute_batch_errors(
            pred_norm=pred_norm,
            target_norm=target_norm,
            orig_sizes=orig_sizes,
            input_size=self.input_size,
        )
        self.err_norm_01_list.append(batch_stats["err_norm_01"])
        self.err_norm_dsnt_list.append(batch_stats["err_norm_dsnt"])
        self.err_res_px_list.append(batch_stats["err_res_px"])
        self.err_orig_px_list.append(batch_stats["err_orig_px"])
        self.angle_err_deg_list.append(batch_stats["angle_err_deg"])

    def summarize(self) -> Dict[str, Any]:
        if not self.err_norm_01_list:
            return {}

        err_norm_01 = np.concatenate(self.err_norm_01_list, axis=0)      # (N, 16)
        err_norm_dsnt = np.concatenate(self.err_norm_dsnt_list, axis=0)  # (N, 16)
        err_res_px = np.concatenate(self.err_res_px_list, axis=0)        # (N, 16)
        err_orig_px = np.concatenate(self.err_orig_px_list, axis=0)      # (N, 16)
        angle_err_deg = np.concatenate(self.angle_err_deg_list, axis=0)  # (N, 8)

        # SDR / PCK Accuracy in normalized [0, 1] space (percentage of landmarks within threshold)
        sdr_thresholds_norm = {
            "SDR@0.5%": 0.005,
            "SDR@1.0%": 0.010,
            "SDR@1.5%": 0.015,
            "SDR@2.0%": 0.020,
            "SDR@3.0%": 0.030,
        }
        accuracy_sdr_norm = {
            name: float(np.mean(err_norm_01 <= thresh) * 100.0)
            for name, thresh in sdr_thresholds_norm.items()
        }

        # PCK Accuracy in original image pixels
        pck_thresholds_px = {
            "PCK@10px": 10.0,
            "PCK@20px": 20.0,
            "PCK@30px": 30.0,
            "PCK@40px": 40.0,
        }
        accuracy_pck_orig_px = {
            name: float(np.mean(err_orig_px <= thresh) * 100.0)
            for name, thresh in pck_thresholds_px.items()
        }

        # Per-vertebra summary (L1, L2, L3, L4)
        per_vertebra: Dict[str, Dict[str, float]] = {}
        for vert_name, idxs in VERTEBRA_GROUPS.items():
            v_norm = err_norm_01[:, idxs]
            v_orig = err_orig_px[:, idxs]
            per_vertebra[vert_name] = {
                "val_mre": float(np.mean(v_norm)),
                "mre_orig_px": float(np.mean(v_orig)),
                "std_orig_px": float(np.std(v_orig)),
                "SDR@2.0%": float(np.mean(v_norm <= 0.020) * 100.0),
                "PCK@20px": float(np.mean(v_orig <= 20.0) * 100.0),
            }

        # Per-line summary (L1a, L1b, L2a, L2b, L3a, L3b, L4a, L4b)
        per_line: Dict[str, Dict[str, float]] = {}
        for line_idx, line_name in enumerate(LINE_NAMES):
            idxs = [2 * line_idx, 2 * line_idx + 1]
            l_norm = err_norm_01[:, idxs]
            l_orig = err_orig_px[:, idxs]
            l_ang = angle_err_deg[:, line_idx]
            per_line[line_name] = {
                "val_mre": float(np.mean(l_norm)),
                "mre_orig_px": float(np.mean(l_orig)),
                "angle_mae_deg": float(np.mean(l_ang)),
                "SDR@2.0%": float(np.mean(l_norm <= 0.020) * 100.0),
            }

        # Per-landmark summary (16 keypoints)
        per_landmark: Dict[str, Dict[str, float]] = {}
        for k in range(NUM_LANDMARKS):
            kp_label = f"{LANDMARK_NAMES[k]} ({LANDMARK_BUU_LABELS[k]})"
            k_norm = err_norm_01[:, k]
            k_orig = err_orig_px[:, k]
            per_landmark[kp_label] = {
                "val_mre": float(np.mean(k_norm)),
                "mre_orig_px": float(np.mean(k_orig)),
                "std_orig_px": float(np.std(k_orig)),
                "SDR@2.0%": float(np.mean(k_norm <= 0.020) * 100.0),
            }

        return {
            "num_samples": int(err_norm_01.shape[0]),
            "val_mre": float(np.mean(err_norm_01)),
            "val_mre_std": float(np.std(err_norm_01)),
            "mre_dsnt_norm": float(np.mean(err_norm_dsnt)),
            "mre_orig_px": float(np.mean(err_orig_px)),
            "std_orig_px": float(np.std(err_orig_px)),
            "median_orig_px": float(np.median(err_orig_px)),
            "mre_resized_px": float(np.mean(err_res_px)),
            "endplate_angle_mae_deg": float(np.mean(angle_err_deg)),
            "accuracy_sdr_normalized": accuracy_sdr_norm,
            "accuracy_pck_orig_px": accuracy_pck_orig_px,
            "per_vertebra": per_vertebra,
            "per_line": per_line,
            "per_landmark": per_landmark,
        }
