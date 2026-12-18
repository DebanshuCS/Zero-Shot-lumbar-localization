"""
Full Lumbar Spine Landmark Localizer:
  Backbone (EfficientNet-B0 / ConvNeXt-Tiny / ResNet50 / VGG16 / Swin-T / etc.)
    -> FPN Neck (Multi-scale pyramid fusion at stride 4)
    -> Heatmap Head (K=16 vertebral landmarks: L1a..L4b)
    -> DSNT Module (Differentiable Spatial-to-Numerical Transform -> (B, 16, 2) coords)
"""

from typing import Dict, Optional, Sequence, Union
import torch
import torch.nn as nn

from configs.default_config import NUM_LANDMARKS
from dsntnn import DSNT2D, normalized_to_pixel_coordinates
from models.backbones import MultiScaleBackbone, normalize_arch_name
from models.fpn import ConvBNAct, FPNNeck


class LumbarDSNTLocalizer(nn.Module):
    """End-to-end Deep CNN + FPN + DSNT Coordinate Regression Network."""

    def __init__(
        self,
        arch: str = "efficientnet_b0",
        num_landmarks: int = NUM_LANDMARKS,
        fpn_channels: int = 256,
        head_channels: int = 128,
        pretrained: bool = True,
        sharpen_alpha: float = 1.0,
    ) -> None:
        super().__init__()
        self.arch = normalize_arch_name(arch)
        self.num_landmarks = num_landmarks
        self.fpn_channels = fpn_channels

        # 1. Multi-scale CNN / Vision Backbone (extracts C2, C3, C4, C5)
        self.backbone = MultiScaleBackbone(arch=self.arch, pretrained=pretrained)

        # 2. Feature Pyramid Network (FPN) Neck
        self.fpn = FPNNeck(
            in_channels_list=self.backbone.out_channels,
            fpn_channels=fpn_channels,
            fuse_all_levels=True,
        )

        # 3. Spatial Heatmap Prediction Head (outputs B x K x H/4 x W/4 unnormalized logits)
        self.heatmap_head = nn.Sequential(
            ConvBNAct(fpn_channels, head_channels, kernel_size=3, padding=1),
            ConvBNAct(head_channels, head_channels, kernel_size=3, padding=1),
            nn.Conv2d(head_channels, num_landmarks, kernel_size=1),
        )

        # 4. DSNT Module (flat_softmax + differentiable soft-argmax expectation)
        self.dsnt = DSNT2D(normalized_coordinates=True, sharpen_alpha=sharpen_alpha)

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        Args:
            x: Input radiograph tensor of shape (B, 3, H, W).

        Returns:
            dict with:
                - 'coords_norm': (B, K, 2) normalized coordinates in [-1, 1] ordered as (x, y)
                - 'heatmaps': (B, K, H/4, W/4) probability heatmaps summing to 1 per landmark
                - 'raw_logits': (B, K, H/4, W/4) pre-softmax logits
                - 'coords_input_px': (B, K, 2) pixel coordinates in input tensor resolution (W, H)
        """
        in_h, in_w = x.shape[-2:]
        pyramid_feats = self.backbone(x)
        fpn_feat = self.fpn(pyramid_feats)
        raw_logits = self.heatmap_head(fpn_feat)
        coords_norm, heatmaps = self.dsnt(raw_logits)
        coords_input_px = normalized_to_pixel_coordinates(
            coords_norm, size=(in_h, in_w)
        )
        return {
            "coords_norm": coords_norm,
            "heatmaps": heatmaps,
            "raw_logits": raw_logits,
            "coords_input_px": coords_input_px,
        }

    @torch.no_grad()
    def predict_original_pixels(
        self,
        x: torch.Tensor,
        orig_sizes: Union[Sequence[Sequence[int]], torch.Tensor],
    ) -> Dict[str, torch.Tensor]:
        """Run inference and map normalized DSNT coordinates directly to each image's
        original (H_orig, W_orig) pixel resolution.
        """
        out = self.forward(x)
        coords_norm = out["coords_norm"]  # (B, K, 2)
        batch_px = []
        for i in range(coords_norm.size(0)):
            h_orig = int(orig_sizes[i][0])
            w_orig = int(orig_sizes[i][1])
            px_i = normalized_to_pixel_coordinates(
                coords_norm[i], size=(h_orig, w_orig)
            )
            batch_px.append(px_i)
        out["coords_orig_px"] = torch.stack(batch_px, dim=0)
        return out


def build_localizer(
    arch: str = "efficientnet_b0",
    num_landmarks: int = NUM_LANDMARKS,
    fpn_channels: int = 256,
    head_channels: int = 128,
    pretrained: bool = True,
    checkpoint_path: Optional[str] = None,
    device: Optional[torch.device] = None,
) -> LumbarDSNTLocalizer:
    """Factory function to construct LumbarDSNTLocalizer and optionally load a checkpoint."""
    model = LumbarDSNTLocalizer(
        arch=arch,
        num_landmarks=num_landmarks,
        fpn_channels=fpn_channels,
        head_channels=head_channels,
        pretrained=pretrained and (checkpoint_path is None),
    )
    if checkpoint_path is not None:
        try:
            ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        except TypeError:
            ckpt = torch.load(checkpoint_path, map_location="cpu")
        state_dict = ckpt.get("model_state_dict", ckpt.get("state_dict", ckpt))
        model.load_state_dict(state_dict, strict=True)
    if device is not None:
        model = model.to(device)
    return model
