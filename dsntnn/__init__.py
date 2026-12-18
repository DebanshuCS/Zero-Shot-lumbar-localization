# Copyright 2017 Aiden Nibali (original dsntnn)
# Adapted and extended with PyTorch 2.x compatibility and nn.Module wrappers
# for Lumbar Spine Landmark Localization (BUU-LSPINE / dataset2024 & LUMOS).

"""
DSNT (Differentiable Spatial to Numerical Transform / soft-argmax) operations
for use in PyTorch computation graphs.
"""

from functools import reduce
from operator import mul
from typing import Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


def linear_expectation(probs: torch.Tensor, values: Sequence[torch.Tensor]) -> torch.Tensor:
    """Compute the marginal linear expectation along each spatial dimension."""
    ndim = probs.dim()
    assert len(values) == ndim - 2, f"Expected {ndim - 2} value vectors, got {len(values)}"
    expectation = []
    for i in range(2, ndim):
        # Marginalise probabilities over all spatial axes except `i`
        marg = probs
        for j in range(ndim - 1, 1, -1):
            if i != j:
                marg = marg.sum(j, keepdim=False)
        # Calculate expectation along axis `i`
        expectation.append((marg * values[len(expectation)]).sum(-1, keepdim=False))
    return torch.stack(expectation, -1)


def normalized_linspace(
    length: int,
    dtype: Optional[torch.dtype] = None,
    device: Optional[torch.device] = None,
) -> torch.Tensor:
    """Generate a vector with values ranging from -1 to 1 corresponding to cell centers.

    For example, if length = 4, returns: [-0.75, -0.25, 0.25, 0.75].
    """
    if isinstance(length, torch.Tensor):
        length = length.to(device, dtype)
    first = -(length - 1.0) / length
    return torch.arange(length, dtype=dtype, device=device) * (2.0 / length) + first


def soft_argmax(heatmaps: torch.Tensor, normalized_coordinates: bool = True) -> torch.Tensor:
    """Compute soft-argmax coordinates (x, y, ...) from normalized probability heatmaps."""
    if normalized_coordinates:
        values = [
            normalized_linspace(d, dtype=heatmaps.dtype, device=heatmaps.device)
            for d in heatmaps.size()[2:]
        ]
    else:
        values = [
            torch.arange(0, d, dtype=heatmaps.dtype, device=heatmaps.device)
            for d in heatmaps.size()[2:]
        ]
    coords = linear_expectation(heatmaps, values)
    # Flip from (y, x) -> (x, y)
    coords = torch.cat(tuple(reversed(coords.split(1, -1))), -1)
    return coords


def dsnt(heatmaps: torch.Tensor, **kwargs) -> torch.Tensor:
    """Differentiable Spatial to Numerical Transform (DSNT).

    Args:
        heatmaps (torch.Tensor): Normalized spatial probability heatmaps of shape (B, K, H, W).
        normalized_coordinates (bool): If True, returns coordinates in [-1, 1].

    Returns:
        torch.Tensor: Numerical coordinates of shape (B, K, 2) ordered as (x, y).
    """
    return soft_argmax(heatmaps, **kwargs)


def sharpen_heatmaps(heatmaps: torch.Tensor, alpha: float) -> torch.Tensor:
    """Sharpen heatmaps by increasing the contrast between high and low probabilities."""
    sharpened_heatmaps = heatmaps ** alpha
    denom = sharpened_heatmaps.flatten(2).sum(-1)
    for _ in range(heatmaps.dim() - 2):
        denom = denom.unsqueeze(-1)
    sharpened_heatmaps = sharpened_heatmaps / (denom + 1e-24)
    return sharpened_heatmaps


def flat_softmax(inp: torch.Tensor) -> torch.Tensor:
    """Compute the spatial softmax with all spatial dimensions flattened per channel."""
    orig_size = inp.size()
    flat = inp.view(-1, reduce(mul, orig_size[2:]))
    flat = F.softmax(flat, -1)
    return flat.view(*orig_size)


def euclidean_losses(actual: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Calculate the Euclidean (L2 radial) losses for multi-point samples.

    Args:
        actual (Tensor): Predictions (B x K x D)
        target (Tensor): Ground truth target (B x K x D)

    Returns:
        Tensor: Per-landmark Euclidean distances (B x K)
    """
    assert actual.size() == target.size(), "input tensors must have the same size"
    return torch.norm(actual - target, p=2, dim=-1, keepdim=False)


def l1_losses(actual: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Calculate the average L1 losses for multi-point samples (B x K)."""
    assert actual.size() == target.size(), "input tensors must have the same size"
    return F.l1_loss(actual, target, reduction="none").mean(-1)


def mse_losses(actual: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Calculate the average squared L2 losses for multi-point samples (B x K)."""
    assert actual.size() == target.size(), "input tensors must have the same size"
    return F.mse_loss(actual, target, reduction="none").mean(-1)


def make_gauss(
    means: torch.Tensor,
    size: Sequence[int],
    sigma: float,
    normalize: bool = True,
) -> torch.Tensor:
    """Draw 2D/ND target Gaussians centered at `means` (in normalized [-1, 1] coordinates).

    Args:
        means: Coordinates containing the Gaussian means (B, K, 2) ordered as (x, y)
        size: Spatial size of generated heatmaps (H, W) in pixels
        sigma: Standard deviation of the Gaussian in heatmap pixels
        normalize: Normalize each Gaussian to sum to 1
    """
    dim_range = range(-1, -(len(size) + 1), -1)
    coords_list = [
        normalized_linspace(s, dtype=means.dtype, device=means.device)
        for s in reversed(size)
    ]

    # dists <- (x - \mu)^2
    dists = [(x - mean) ** 2 for x, mean in zip(coords_list, means.split(1, -1))]

    # ks <- -1 / (2 \sigma^2)
    stddevs = [2 * sigma / s for s in reversed(size)]
    ks = [-0.5 * (1 / stddev) ** 2 for stddev in stddevs]

    exps = [(dist * k).exp() for k, dist in zip(ks, dists)]

    # Combine dimensions of the Gaussian
    gauss = reduce(
        mul,
        [
            reduce(
                lambda t, d: t.unsqueeze(d),
                filter(lambda d: d != dim, dim_range),
                dist,
            )
            for dim, dist in zip(dim_range, exps)
        ],
    )

    if not normalize:
        return gauss

    val_sum = reduce(lambda t, dim: t.sum(dim, keepdim=True), dim_range, gauss) + 1e-24
    return gauss / val_sum


def average_loss(losses: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
    """Calculate the average of per-location losses with optional visibility mask."""
    if mask is not None:
        assert mask.size() == losses.size(), "mask must be the same size as losses"
        losses = losses * mask
        denom = mask.sum()
    else:
        denom = losses.numel()

    if isinstance(denom, int):
        denom = max(denom, 1)
    else:
        denom = denom.clamp(1)

    return losses.sum() / denom


def _kl(p: torch.Tensor, q: torch.Tensor, ndims: int) -> torch.Tensor:
    eps = 1e-24
    unsummed_kl = p * ((p + eps).log() - (q + eps).log())
    kl_values = reduce(lambda t, _: t.sum(-1, keepdim=False), range(ndims), unsummed_kl)
    return kl_values


def _js(p: torch.Tensor, q: torch.Tensor, ndims: int) -> torch.Tensor:
    m = 0.5 * (p + q)
    return 0.5 * _kl(p, m, ndims) + 0.5 * _kl(q, m, ndims)


def _divergence_reg_losses(
    heatmaps: torch.Tensor,
    mu_t: torch.Tensor,
    sigma_t: float,
    divergence,
) -> torch.Tensor:
    ndims = mu_t.size(-1)
    assert heatmaps.dim() == ndims + 2, f"expected heatmaps to be a {ndims + 2}D tensor"
    assert heatmaps.size()[:-ndims] == mu_t.size()[:-1]

    gauss = make_gauss(mu_t, heatmaps.size()[2:], sigma_t)
    divergences = divergence(heatmaps, gauss, ndims)
    return divergences


def kl_reg_losses(heatmaps: torch.Tensor, mu_t: torch.Tensor, sigma_t: float) -> torch.Tensor:
    """Calculate Kullback-Leibler divergences between heatmaps and target Gaussians."""
    return _divergence_reg_losses(heatmaps, mu_t, sigma_t, _kl)


def js_reg_losses(heatmaps: torch.Tensor, mu_t: torch.Tensor, sigma_t: float) -> torch.Tensor:
    """Calculate Jensen-Shannon divergences between heatmaps and target Gaussians."""
    return _divergence_reg_losses(heatmaps, mu_t, sigma_t, _js)


def variance_reg_losses(heatmaps: torch.Tensor, sigma_t: float) -> torch.Tensor:
    """Calculate the loss between heatmap variances and target variance."""
    values = [
        normalized_linspace(d, dtype=heatmaps.dtype, device=heatmaps.device)
        for d in heatmaps.size()[2:]
    ]
    mu = linear_expectation(heatmaps, values)
    values = [(a - b.squeeze(0)) ** 2 for a, b in zip(values, mu.split(1, -1))]
    var = linear_expectation(heatmaps, values)

    heatmap_size = torch.tensor(
        list(heatmaps.size()[2:]), dtype=var.dtype, device=var.device
    )
    actual_variance = var * (heatmap_size / 2) ** 2
    target_variance = sigma_t ** 2
    sq_error = (actual_variance - target_variance) ** 2

    return sq_error.sum(-1, keepdim=False)


def normalized_to_pixel_coordinates(
    coords: torch.Tensor, size: Sequence[int]
) -> torch.Tensor:
    """Convert from normalized coordinates [-1, 1] to pixel coordinates [0, W-1] x [0, H-1].

    Args:
        coords: Coordinate tensor (..., 2) ordered as (x, y).
        size: Spatial dimensions ordered as (height, width).
    """
    if torch.is_tensor(coords):
        size_t = coords.new_tensor(size).flip(-1)
        return 0.5 * ((coords + 1) * size_t - 1)
    size_flipped = list(reversed(size))
    return 0.5 * ((coords + 1) * size_flipped - 1)


def pixel_to_normalized_coordinates(
    coords: torch.Tensor, size: Sequence[int]
) -> torch.Tensor:
    """Convert from pixel coordinates [0, W-1] x [0, H-1] to normalized coordinates [-1, 1].

    Args:
        coords: Coordinate tensor (..., 2) ordered as (x, y).
        size: Spatial dimensions ordered as (height, width).
    """
    if torch.is_tensor(coords):
        size_t = coords.new_tensor(size).flip(-1)
        return ((2 * coords + 1) / size_t) - 1
    size_flipped = list(reversed(size))
    return ((2 * coords + 1) / size_flipped) - 1


class DSNT2D(nn.Module):
    """Modular PyTorch nn.Module wrapper for 2D DSNT coordinate regression.

    Takes raw unnormalized spatial logits (B, K, H, W), applies spatial flat_softmax
    (and optional sharpening), and computes normalized coordinates in [-1, 1] via DSNT.
    """

    def __init__(
        self,
        normalized_coordinates: bool = True,
        sharpen_alpha: float = 1.0,
    ) -> None:
        super().__init__()
        self.normalized_coordinates = normalized_coordinates
        self.sharpen_alpha = sharpen_alpha

    def forward(
        self, raw_logits: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            raw_logits: Unnormalized spatial feature maps of shape (B, K, H, W).

        Returns:
            coords: Differentiable 2D coordinates of shape (B, K, 2) in (x, y) order.
            heatmaps: Normalized spatial probability distributions of shape (B, K, H, W).
        """
        heatmaps = flat_softmax(raw_logits)
        if self.sharpen_alpha != 1.0:
            heatmaps = sharpen_heatmaps(heatmaps, self.sharpen_alpha)
        coords = dsnt(heatmaps, normalized_coordinates=self.normalized_coordinates)
        return coords, heatmaps
