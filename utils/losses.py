"""
Loss Functions for DSNT Lumbar Spine Landmark Localization.

Follows Nibali et al., "Numerical Coordinate Regression with Convolutional Neural Networks":
    L_total = L_euclidean(coords_pred, coords_gt)
            + lambda_reg * L_divergence(heatmaps_pred, N(coords_gt, sigma_t^2))
            + lambda_wing * L_wing(coords_pred, coords_gt)
"""

from typing import Dict
import math
import torch
import torch.nn as nn

from dsntnn import (
    average_loss,
    euclidean_losses,
    js_reg_losses,
    kl_reg_losses,
    l1_losses,
    variance_reg_losses,
)


def wing_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    w: float = 0.08,
    epsilon: float = 0.015,
) -> torch.Tensor:
    """Wing loss in normalized coordinate space for high precision on small errors."""
    diff = (pred - target).abs()
    c = w * (1.0 - math.log(1.0 + w / epsilon))
    loss = torch.where(
        diff < w,
        w * torch.log(1.0 + diff / epsilon),
        diff - c,
    )
    return loss.mean(dim=-1)


class DSNTLandmarkLoss(nn.Module):
    """Composite DSNT Loss: Euclidean (MRE) + JS/KL Heatmap Regularization + optional Wing loss."""

    def __init__(
        self,
        reg_type: str = "js",
        reg_weight: float = 1.0,
        sigma_t: float = 1.5,
        wing_weight: float = 0.25,
    ) -> None:
        super().__init__()
        self.reg_type = reg_type.lower()
        self.reg_weight = reg_weight
        self.sigma_t = sigma_t
        self.wing_weight = wing_weight

    def forward(
        self,
        coords_norm: torch.Tensor,
        heatmaps: torch.Tensor,
        target_norm: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        """
        Args:
            coords_norm: Predicted normalized coordinates (B, K, 2) in [-1, 1]
            heatmaps: Predicted spatial probability heatmaps (B, K, H, W)
            target_norm: Ground-truth normalized coordinates (B, K, 2) in [-1, 1]
        """
        # 1. Euclidean coordinate loss in [-1, 1] space
        euc_per_kp = euclidean_losses(coords_norm, target_norm)
        loss_euc = average_loss(euc_per_kp)

        # Normalized MRE in [0, 1] image space (matches report.json `val_mre` convention)
        mre_01 = 0.5 * loss_euc

        # 2. Spatial heatmap regularization (JS or KL divergence against target 2D Gaussian)
        if self.reg_type == "js":
            reg_per_kp = js_reg_losses(heatmaps, target_norm, sigma_t=self.sigma_t)
        elif self.reg_type == "kl":
            reg_per_kp = kl_reg_losses(heatmaps, target_norm, sigma_t=self.sigma_t)
        elif self.reg_type == "variance":
            reg_per_kp = variance_reg_losses(heatmaps, sigma_t=self.sigma_t)
        elif self.reg_type == "none":
            reg_per_kp = torch.zeros_like(euc_per_kp)
        else:
            raise ValueError(f"Unknown reg_type '{self.reg_type}'. Use 'js', 'kl', 'variance', or 'none'.")

        loss_reg = average_loss(reg_per_kp)

        # 3. Optional Wing loss for sub-pixel refinement
        if self.wing_weight > 0:
            loss_wing = average_loss(wing_loss(coords_norm, target_norm))
        else:
            loss_wing = torch.zeros_like(loss_euc)

        loss_l1 = average_loss(l1_losses(coords_norm, target_norm))

        total_loss = (
            loss_euc
            + self.reg_weight * loss_reg
            + self.wing_weight * loss_wing
        )

        return {
            "loss": total_loss,
            "loss_euc": loss_euc,
            "loss_reg": loss_reg,
            "loss_wing": loss_wing,
            "loss_l1": loss_l1,
            "val_mre": mre_01,
        }
