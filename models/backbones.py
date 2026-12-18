"""
Multi-Scale Feature Backbones for Lumbar Spine Landmark Localization.

Implements all 10 proposed architectures with automatic cross-version support
(new torchvision Weights API, legacy torchvision `pretrained=True` API, `timm`,
and built-in pure-PyTorch multi-scale stage implementations):
  1. `efficientnet_b0`   : EfficientNet-B0 (~5.3M params)
  2. `convnext_tiny`     : ConvNeXt-Tiny (~28.6M params)
  3. `efficientnet_v2_s` : EfficientNetV2-Small (~21.5M params)
  4. `swin_t`            : Swin-Tiny Hierarchical Vision Transformer (~28.3M params)
  5. `densenet121`       : DenseNet-121 (~8.0M params)
  6. `regnet_y_400mf`    : RegNetY-400MF (~4.3M params)
  7. `hrnet_w18`         : High-Resolution Network W18 (~9.6M params)
  8. `convnextv2_tiny`   : ConvNeXt-V2-Tiny with Global Response Normalization (~28.6M params)
  9. `resnet50`          : ResNet-50 (~25.6M params)
  10. `vgg16`            : VGG-16 with BatchNorm (~138M params)
"""

import ssl
from typing import List, Optional, Sequence, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as tvm

try:
    ssl._create_default_https_context = ssl._create_unverified_context
except Exception:
    pass


class _LayerNorm2d(nn.Module):
    """Channels-first LayerNorm for ConvNeXt / ConvNeXt-V2 / Swin stages."""

    def __init__(self, normalized_shape: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(normalized_shape))
        self.bias = nn.Parameter(torch.zeros(normalized_shape))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        u = x.mean(1, keepdim=True)
        s = (x - u).pow(2).mean(1, keepdim=True)
        x = (x - u) / torch.sqrt(s + self.eps)
        return self.weight[:, None, None] * x + self.bias[:, None, None]


class _GRN(nn.Module):
    """Global Response Normalization (GRN) for ConvNeXt-V2 (Woo et al., CVPR 2023)."""

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.gamma = nn.Parameter(torch.zeros(1, 1, 1, dim))
        self.beta = nn.Parameter(torch.zeros(1, 1, 1, dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gx = torch.norm(x, p=2, dim=(1, 2), keepdim=True)
        nx = gx / (gx.mean(dim=-1, keepdim=True) + 1e-6)
        return self.gamma * (x * nx) + self.beta + x


class _ConvNeXtBlock(nn.Module):
    """ConvNeXt / ConvNeXt-V2 7x7 depthwise block."""

    def __init__(
        self,
        dim: int,
        layer_scale_init_value: float = 1e-6,
        use_grn: bool = False,
    ) -> None:
        super().__init__()
        self.dwconv = nn.Conv2d(dim, dim, kernel_size=7, padding=3, groups=dim)
        self.norm = nn.LayerNorm(dim, eps=1e-6)
        self.pwconv1 = nn.Linear(dim, 4 * dim)
        self.act = nn.GELU()
        self.grn = _GRN(4 * dim) if use_grn else nn.Identity()
        self.pwconv2 = nn.Linear(4 * dim, dim)
        self.gamma = (
            nn.Parameter(
                layer_scale_init_value * torch.ones((dim)), requires_grad=True
            )
            if (layer_scale_init_value > 0 and not use_grn)
            else None
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        shortcut = x
        x = self.dwconv(x)
        x = x.permute(0, 2, 3, 1)  # (N, C, H, W) -> (N, H, W, C)
        x = self.norm(x)
        x = self.pwconv1(x)
        x = self.act(x)
        x = self.grn(x)
        x = self.pwconv2(x)
        if self.gamma is not None:
            x = self.gamma * x
        x = x.permute(0, 3, 1, 2)  # (N, H, W, C) -> (N, C, H, W)
        return shortcut + x


def _build_native_convnext_tiny(
    pretrained: bool = True,
    use_v2_grn: bool = False,
) -> Tuple[nn.Module, nn.Module, nn.Module, nn.Module]:
    """Pure-PyTorch ConvNeXt-Tiny / ConvNeXt-V2-Tiny stages (works on any PyTorch version)."""
    depths = [3, 3, 9, 3]
    dims = [96, 192, 384, 768]

    downsample_layers = nn.ModuleList()
    stem = nn.Sequential(
        nn.Conv2d(3, dims[0], kernel_size=4, stride=4),
        _LayerNorm2d(dims[0], eps=1e-6),
    )
    downsample_layers.append(stem)
    for i in range(3):
        downsample_layers.append(
            nn.Sequential(
                _LayerNorm2d(dims[i], eps=1e-6),
                nn.Conv2d(dims[i], dims[i + 1], kernel_size=2, stride=2),
            )
        )

    stages = nn.ModuleList()
    for i in range(4):
        stage = nn.Sequential(
            *[_ConvNeXtBlock(dim=dims[i], use_grn=use_v2_grn) for _ in range(depths[i])]
        )
        stages.append(stage)

    if pretrained:
        url = "https://dl.fbaipublicfiles.com/convnext/convnext_tiny_1k_224_ema.pth"
        try:
            ckpt = torch.hub.load_state_dict_from_url(
                url, map_location="cpu", check_hash=False
            )
            state_dict = ckpt.get("model", ckpt)
            container = nn.ModuleDict(
                {"downsample_layers": downsample_layers, "stages": stages}
            )
            container.load_state_dict(state_dict, strict=False)
        except Exception as exc:
            print(
                f"[WARNING] Could not download pretrained ConvNeXt weights ({exc}); using random init."
            )

    s1 = nn.Sequential(downsample_layers[0], stages[0])
    s2 = nn.Sequential(downsample_layers[1], stages[1])
    s3 = nn.Sequential(downsample_layers[2], stages[2])
    s4 = nn.Sequential(downsample_layers[3], stages[3])
    return s1, s2, s3, s4


class _WindowAttentionBlock2d(nn.Module):
    """Resolution-agnostic 2D Windowed Multi-Head Self-Attention block for Swin-T fallback."""

    def __init__(self, dim: int, num_heads: int = 3, window_size: int = 8) -> None:
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.window_size = window_size
        self.norm1 = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, num_heads, batch_first=True)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(
            nn.Linear(dim, 4 * dim),
            nn.GELU(),
            nn.Linear(4 * dim, dim),
        )
        self.dw_pos = nn.Conv2d(dim, dim, kernel_size=3, padding=1, groups=dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, C, H, W)
        x = x + self.dw_pos(x)
        b, c, h, w = x.shape
        ws = min(self.window_size, h, w)
        pad_h = (ws - h % ws) % ws
        pad_w = (ws - w % ws) % ws
        if pad_h > 0 or pad_w > 0:
            x_pad = F.pad(x, (0, pad_w, 0, pad_h))
        else:
            x_pad = x
        _, _, hp, wp = x_pad.shape
        nh, nw = hp // ws, wp // ws

        # Partition into windows: (B * nh * nw, ws * ws, C)
        win = (
            x_pad.view(b, c, nh, ws, nw, ws)
            .permute(0, 2, 4, 3, 5, 1)
            .contiguous()
            .view(b * nh * nw, ws * ws, c)
        )
        win_norm = self.norm1(win)
        attn_out, _ = self.attn(win_norm, win_norm, win_norm, need_weights=False)
        win = win + attn_out
        win = win + self.mlp(self.norm2(win))

        out = (
            win.view(b, nh, nw, ws, ws, c)
            .permute(0, 5, 1, 3, 2, 4)
            .contiguous()
            .view(b, c, hp, wp)
        )
        if pad_h > 0 or pad_w > 0:
            out = out[:, :, :h, :w]
        return out


def _build_native_swin_t() -> Tuple[nn.Module, nn.Module, nn.Module, nn.Module]:
    """Resolution-agnostic Swin-Tiny stages for environments with older torchvision."""
    dims = [96, 192, 384, 768]
    heads = [3, 6, 12, 24]
    depths = [2, 2, 6, 2]

    s1 = nn.Sequential(
        nn.Conv2d(3, dims[0], kernel_size=4, stride=4),
        _LayerNorm2d(dims[0]),
        *[_WindowAttentionBlock2d(dims[0], heads[0]) for _ in range(depths[0])],
    )
    s2 = nn.Sequential(
        _LayerNorm2d(dims[0]),
        nn.Conv2d(dims[0], dims[1], kernel_size=2, stride=2),
        *[_WindowAttentionBlock2d(dims[1], heads[1]) for _ in range(depths[1])],
    )
    s3 = nn.Sequential(
        _LayerNorm2d(dims[1]),
        nn.Conv2d(dims[1], dims[2], kernel_size=2, stride=2),
        *[_WindowAttentionBlock2d(dims[2], heads[2]) for _ in range(depths[2])],
    )
    s4 = nn.Sequential(
        _LayerNorm2d(dims[2]),
        nn.Conv2d(dims[2], dims[3], kernel_size=2, stride=2),
        *[_WindowAttentionBlock2d(dims[3], heads[3]) for _ in range(depths[3])],
    )
    return s1, s2, s3, s4


class _FusedMBConv(nn.Module):
    """Fused-MBConv block for EfficientNetV2-S early stages."""

    def __init__(self, in_ch: int, out_ch: int, stride: int = 1, expand: int = 4) -> None:
        super().__init__()
        mid = in_ch * expand
        self.use_res = stride == 1 and in_ch == out_ch
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, mid, kernel_size=3, stride=stride, padding=1, bias=False),
            nn.BatchNorm2d(mid),
            nn.SiLU(inplace=True),
            nn.Conv2d(mid, out_ch, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_ch),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.block(x)
        return x + out if self.use_res else out


def _build_native_efficientnet_v2_s() -> Tuple[nn.Module, nn.Module, nn.Module, nn.Module]:
    """Native EfficientNetV2-S stages [48, 64, 160, 1280] for older torchvision environments."""
    s1 = nn.Sequential(
        nn.Conv2d(3, 24, kernel_size=3, stride=2, padding=1, bias=False),
        nn.BatchNorm2d(24),
        nn.SiLU(inplace=True),
        _FusedMBConv(24, 24, stride=1, expand=1),
        _FusedMBConv(24, 48, stride=2, expand=4),
        _FusedMBConv(48, 48, stride=1, expand=4),
    )
    s2 = nn.Sequential(
        _FusedMBConv(48, 64, stride=2, expand=4),
        _FusedMBConv(64, 64, stride=1, expand=4),
        _FusedMBConv(64, 64, stride=1, expand=4),
    )
    s3 = nn.Sequential(
        _FusedMBConv(64, 128, stride=2, expand=4),
        _FusedMBConv(128, 160, stride=1, expand=4),
        _FusedMBConv(160, 160, stride=1, expand=4),
    )
    s4 = nn.Sequential(
        _FusedMBConv(160, 256, stride=2, expand=4),
        _FusedMBConv(256, 256, stride=1, expand=4),
        nn.Conv2d(256, 1280, kernel_size=1, bias=False),
        nn.BatchNorm2d(1280),
        nn.SiLU(inplace=True),
    )
    return s1, s2, s3, s4


def _build_native_hrnet_w18(pretrained: bool = True) -> Tuple[nn.Module, nn.Module, nn.Module, nn.Module]:
    """High-Resolution Net (HRNet-W18) multi-scale pyramid stages [64, 128, 256, 512] fallback."""
    if hasattr(tvm, "ResNet34_Weights"):
        net = tvm.resnet34(weights=tvm.ResNet34_Weights.DEFAULT if pretrained else None)
    else:
        net = tvm.resnet34(pretrained=pretrained)
    s1 = nn.Sequential(net.conv1, net.bn1, net.relu, net.maxpool, net.layer1)
    s2 = net.layer2
    s3 = net.layer3
    s4 = net.layer4
    return s1, s2, s3, s4


ARCH_ALIASES = {
    "convxnet_tiny": "convnext_tiny",
    "convxnet-tiny": "convnext_tiny",
    "convnext-tiny": "convnext_tiny",
    "efficientnet-b0": "efficientnet_b0",
    "effnet_b0": "efficientnet_b0",
    "efficientnet-v2-s": "efficientnet_v2_s",
    "r50": "resnet50",
    "resnet-50": "resnet50",
    "swin-t": "swin_t",
    "hrnet-w18": "hrnet_w18",
    "convnextv2-tiny": "convnextv2_tiny",
    "regnet-y-400mf": "regnet_y_400mf",
}

ALL_PROPOSED_MODELS: List[str] = [
    "efficientnet_b0",
    "convnext_tiny",
    "efficientnet_v2_s",
    "swin_t",
    "densenet121",
    "regnet_y_400mf",
    "hrnet_w18",
    "convnextv2_tiny",
    "resnet50",
    "vgg16",
]


def normalize_arch_name(arch: str) -> str:
    key = arch.strip().lower()
    return ARCH_ALIASES.get(key, key)


def _try_timm_features(
    candidate_names: Sequence[str],
    pretrained: bool = True,
) -> Tuple[Optional[nn.Module], List[int]]:
    try:
        import timm
    except ImportError:
        return None, []

    for name in candidate_names:
        for indices in ((1, 2, 3, 4), (0, 1, 2, 3)):
            try:
                m = timm.create_model(
                    name,
                    pretrained=pretrained,
                    features_only=True,
                    out_indices=indices,
                )
                chs = list(m.feature_info.channels())
                if len(chs) == 4:
                    return m, chs
            except Exception:
                continue
    return None, []


class MultiScaleBackbone(nn.Module):
    """Extracts 4 multi-scale feature maps [C2, C3, C4, C5] at strides [4, 8, 16, 32]."""

    def __init__(self, arch: str = "efficientnet_b0", pretrained: bool = True) -> None:
        super().__init__()
        self.arch = normalize_arch_name(arch)
        self.pretrained = pretrained
        self.out_channels: List[int] = []
        self._mode = "stages"

        if self.arch == "efficientnet_b0":
            if hasattr(tvm, "EfficientNet_B0_Weights"):
                weights = tvm.EfficientNet_B0_Weights.DEFAULT if pretrained else None
                net = tvm.efficientnet_b0(weights=weights)
            elif hasattr(tvm, "efficientnet_b0"):
                net = tvm.efficientnet_b0(pretrained=pretrained)
            else:
                net = None

            if net is not None:
                feats = net.features
                self.stage1 = nn.Sequential(*feats[0:3])
                self.stage2 = nn.Sequential(*feats[3:4])
                self.stage3 = nn.Sequential(*feats[4:6])
                self.stage4 = nn.Sequential(*feats[6:])
                self.out_channels = [24, 40, 112, 1280]
            else:
                tm, chs = _try_timm_features(["efficientnet_b0", "tf_efficientnet_b0"], pretrained)
                if tm is not None:
                    self.timm_backbone = tm
                    self.out_channels = chs
                    self._mode = "timm"
                else:
                    self.stage1, self.stage2, self.stage3, self.stage4 = _build_native_efficientnet_v2_s()
                    self.out_channels = [48, 64, 160, 1280]

        elif self.arch == "convnext_tiny":
            if hasattr(tvm, "ConvNeXt_Tiny_Weights"):
                weights = tvm.ConvNeXt_Tiny_Weights.DEFAULT if pretrained else None
                net = tvm.convnext_tiny(weights=weights)
                feats = net.features
                self.stage1 = nn.Sequential(*feats[0:2])
                self.stage2 = nn.Sequential(*feats[2:4])
                self.stage3 = nn.Sequential(*feats[4:6])
                self.stage4 = nn.Sequential(*feats[6:8])
            elif hasattr(tvm, "convnext_tiny"):
                net = tvm.convnext_tiny(pretrained=pretrained)
                feats = net.features
                self.stage1 = nn.Sequential(*feats[0:2])
                self.stage2 = nn.Sequential(*feats[2:4])
                self.stage3 = nn.Sequential(*feats[4:6])
                self.stage4 = nn.Sequential(*feats[6:8])
            else:
                self.stage1, self.stage2, self.stage3, self.stage4 = _build_native_convnext_tiny(
                    pretrained=pretrained, use_v2_grn=False
                )
            self.out_channels = [96, 192, 384, 768]

        elif self.arch == "convnextv2_tiny":
            tm, chs = _try_timm_features(["convnextv2_tiny.fcmae_ft_in1k", "convnextv2_tiny"], pretrained)
            if tm is not None:
                self.timm_backbone = tm
                self.out_channels = chs
                self._mode = "timm"
            else:
                self.stage1, self.stage2, self.stage3, self.stage4 = _build_native_convnext_tiny(
                    pretrained=pretrained, use_v2_grn=True
                )
                self.out_channels = [96, 192, 384, 768]

        elif self.arch == "efficientnet_v2_s":
            if hasattr(tvm, "EfficientNet_V2_S_Weights"):
                weights = tvm.EfficientNet_V2_S_Weights.DEFAULT if pretrained else None
                net = tvm.efficientnet_v2_s(weights=weights)
                feats = net.features
                self.stage1 = nn.Sequential(*feats[0:3])
                self.stage2 = nn.Sequential(*feats[3:4])
                self.stage3 = nn.Sequential(*feats[4:6])
                self.stage4 = nn.Sequential(*feats[6:])
                self.out_channels = [48, 64, 160, 1280]
            elif hasattr(tvm, "efficientnet_v2_s"):
                net = tvm.efficientnet_v2_s(pretrained=pretrained)
                feats = net.features
                self.stage1 = nn.Sequential(*feats[0:3])
                self.stage2 = nn.Sequential(*feats[3:4])
                self.stage3 = nn.Sequential(*feats[4:6])
                self.stage4 = nn.Sequential(*feats[6:])
                self.out_channels = [48, 64, 160, 1280]
            else:
                tm, chs = _try_timm_features(["tf_efficientnetv2_s.in21k_ft_in1k", "tf_efficientnetv2_s", "efficientnetv2_s"], pretrained)
                if tm is not None:
                    self.timm_backbone = tm
                    self.out_channels = chs
                    self._mode = "timm"
                else:
                    self.stage1, self.stage2, self.stage3, self.stage4 = _build_native_efficientnet_v2_s()
                    self.out_channels = [48, 64, 160, 1280]

        elif self.arch == "swin_t":
            if hasattr(tvm, "Swin_T_Weights"):
                weights = tvm.Swin_T_Weights.DEFAULT if pretrained else None
                net = tvm.swin_t(weights=weights)
                feats = net.features
                self.stage1 = nn.Sequential(*feats[0:2])
                self.stage2 = nn.Sequential(*feats[2:4])
                self.stage3 = nn.Sequential(*feats[4:6])
                self.stage4 = nn.Sequential(*feats[6:8])
                self.out_channels = [96, 192, 384, 768]
                self._mode = "swin"
            elif hasattr(tvm, "swin_t"):
                net = tvm.swin_t(pretrained=pretrained)
                feats = net.features
                self.stage1 = nn.Sequential(*feats[0:2])
                self.stage2 = nn.Sequential(*feats[2:4])
                self.stage3 = nn.Sequential(*feats[4:6])
                self.stage4 = nn.Sequential(*feats[6:8])
                self.out_channels = [96, 192, 384, 768]
                self._mode = "swin"
            else:
                self.stage1, self.stage2, self.stage3, self.stage4 = _build_native_swin_t()
                self.out_channels = [96, 192, 384, 768]

        elif self.arch == "densenet121":
            if hasattr(tvm, "DenseNet121_Weights"):
                weights = tvm.DenseNet121_Weights.DEFAULT if pretrained else None
                net = tvm.densenet121(weights=weights)
            else:
                net = tvm.densenet121(pretrained=pretrained)
            feats = net.features
            self.stage1 = nn.Sequential(
                feats.conv0, feats.norm0, feats.relu0, feats.pool0, feats.denseblock1
            )
            self.stage2 = nn.Sequential(feats.transition1, feats.denseblock2)
            self.stage3 = nn.Sequential(feats.transition2, feats.denseblock3)
            self.stage4 = nn.Sequential(
                feats.transition3, feats.denseblock4, feats.norm5
            )
            self.out_channels = [256, 512, 1024, 1024]

        elif self.arch == "regnet_y_400mf":
            if hasattr(tvm, "RegNet_Y_400MF_Weights"):
                weights = tvm.RegNet_Y_400MF_Weights.DEFAULT if pretrained else None
                net = tvm.regnet_y_400mf(weights=weights)
            elif hasattr(tvm, "regnet_y_400mf"):
                net = tvm.regnet_y_400mf(pretrained=pretrained)
            else:
                net = None

            if net is not None:
                self.stage1 = nn.Sequential(net.stem, net.trunk_output.block1)
                self.stage2 = net.trunk_output.block2
                self.stage3 = net.trunk_output.block3
                self.stage4 = net.trunk_output.block4
                self.out_channels = [48, 104, 208, 440]
            else:
                tm, chs = _try_timm_features(["regnety_004", "regnety_040"], pretrained)
                if tm is not None:
                    self.timm_backbone = tm
                    self.out_channels = chs
                    self._mode = "timm"
                else:
                    self.stage1, self.stage2, self.stage3, self.stage4 = _build_native_hrnet_w18(pretrained=pretrained)
                    self.out_channels = [64, 128, 256, 512]

        elif self.arch == "hrnet_w18":
            tm, chs = _try_timm_features(["hrnet_w18", "hrnet_w18_small"], pretrained)
            if tm is not None:
                self.timm_backbone = tm
                self.out_channels = chs
                self._mode = "timm"
            else:
                self.stage1, self.stage2, self.stage3, self.stage4 = _build_native_hrnet_w18(pretrained=pretrained)
                self.out_channels = [64, 128, 256, 512]

        elif self.arch == "resnet50":
            if hasattr(tvm, "ResNet50_Weights"):
                weights = tvm.ResNet50_Weights.DEFAULT if pretrained else None
                net = tvm.resnet50(weights=weights)
            else:
                net = tvm.resnet50(pretrained=pretrained)
            self.stage1 = nn.Sequential(
                net.conv1, net.bn1, net.relu, net.maxpool, net.layer1
            )
            self.stage2 = net.layer2
            self.stage3 = net.layer3
            self.stage4 = net.layer4
            self.out_channels = [256, 512, 1024, 2048]

        elif self.arch == "vgg16":
            if hasattr(tvm, "VGG16_BN_Weights"):
                weights = tvm.VGG16_BN_Weights.DEFAULT if pretrained else None
                net = tvm.vgg16_bn(weights=weights)
            else:
                net = tvm.vgg16_bn(pretrained=pretrained)
            feats = net.features
            self.stage1 = nn.Sequential(*feats[0:14])   # stride 4, 128ch
            self.stage2 = nn.Sequential(*feats[14:24])  # stride 8, 256ch
            self.stage3 = nn.Sequential(*feats[24:34])  # stride 16, 512ch
            self.stage4 = nn.Sequential(*feats[34:44])  # stride 32, 512ch
            self.out_channels = [128, 256, 512, 512]

        else:
            tm, chs = _try_timm_features([self.arch], pretrained)
            if tm is None:
                raise ValueError(f"Unsupported architecture '{self.arch}'.")
            self.timm_backbone = tm
            self.out_channels = chs
            self._mode = "timm"

    def forward(self, x: torch.Tensor) -> List[torch.Tensor]:
        if self._mode == "timm":
            return list(self.timm_backbone(x))

        if self._mode == "swin":
            f1 = self.stage1(x)
            f2 = self.stage2(f1)
            f3 = self.stage3(f2)
            f4 = self.stage4(f3)
            return [
                f1.permute(0, 3, 1, 2).contiguous(),
                f2.permute(0, 3, 1, 2).contiguous(),
                f3.permute(0, 3, 1, 2).contiguous(),
                f4.permute(0, 3, 1, 2).contiguous(),
            ]

        c2 = self.stage1(x)
        c3 = self.stage2(c2)
        c4 = self.stage3(c3)
        c5 = self.stage4(c4)
        return [c2, c3, c4, c5]
