"""
Feature Pyramid Network (FPN) Neck for Multi-Scale Landmark Localization.

Fuses multi-scale features [C2, C3, C4, C5] (strides 4, 8, 16, 32) via top-down
lateral pathways and aggregates pyramid levels [P2, P3, P4, P5] into a high-resolution
feature representation at stride 4 (H/4 x W/4).
"""

from typing import List, Sequence
import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvBNAct(nn.Module):
    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        kernel_size: int = 3,
        padding: int = 1,
    ) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=kernel_size, padding=padding, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.SiLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class FPNNeck(nn.Module):
    """Top-down Feature Pyramid Network with multi-scale P2-P5 fusion."""

    def __init__(
        self,
        in_channels_list: Sequence[int],
        fpn_channels: int = 256,
        fuse_all_levels: bool = True,
    ) -> None:
        super().__init__()
        self.in_channels_list = list(in_channels_list)
        self.fpn_channels = fpn_channels
        self.fuse_all_levels = fuse_all_levels

        # 1x1 lateral projections
        self.lateral_convs = nn.ModuleList(
            [nn.Conv2d(in_ch, fpn_channels, kernel_size=1) for in_ch in self.in_channels_list]
        )

        # 3x3 smoothing convolutions on each pyramid level
        self.output_convs = nn.ModuleList(
            [ConvBNAct(fpn_channels, fpn_channels, kernel_size=3, padding=1) for _ in self.in_channels_list]
        )

        if self.fuse_all_levels:
            # Fuse [P2, upsample(P3), upsample(P4), upsample(P5)] -> fpn_channels
            self.fusion_conv = ConvBNAct(
                fpn_channels * len(self.in_channels_list),
                fpn_channels,
                kernel_size=3,
                padding=1,
            )

    def forward(self, features: List[torch.Tensor]) -> torch.Tensor:
        assert len(features) == len(self.in_channels_list)

        laterals = [
            lat_conv(feat) for lat_conv, feat in zip(self.lateral_convs, features)
        ]

        # Top-down pathway: from C5 down to C2
        for i in range(len(laterals) - 1, 0, -1):
            target_size = laterals[i - 1].shape[-2:]
            laterals[i - 1] = laterals[i - 1] + F.interpolate(
                laterals[i], size=target_size, mode="bilinear", align_corners=False
            )

        pyramid = [
            out_conv(lat) for out_conv, lat in zip(self.output_convs, laterals)
        ]

        # Finest resolution feature map P2 (stride 4: H/4 x W/4)
        p2_size = pyramid[0].shape[-2:]
        if not self.fuse_all_levels:
            return pyramid[0]

        upsampled = [pyramid[0]]
        for p_lvl in pyramid[1:]:
            upsampled.append(
                F.interpolate(p_lvl, size=p2_size, mode="bilinear", align_corners=False)
            )
        fused = torch.cat(upsampled, dim=1)
        return self.fusion_conv(fused)
