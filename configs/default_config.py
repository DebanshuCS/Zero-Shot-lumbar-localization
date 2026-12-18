"""
Configuration & Constants for Lumbar Spine Landmark Localization (L1a-L4b).

Matches BUU-LSPINE (dataset2024 AP & LA views) and LUMOS inference output schema.
"""

from pathlib import Path
from typing import Dict, List, Tuple

# Base directory resolution:
# Prioritizes `/nas_hcfc/debanshu001/Loc_LUMOS` when running on the remote server (10.1.19.30),
# and falls back to the local repository root otherwise.
REMOTE_BASE_DIR = Path("/nas_hcfc/debanshu001/Loc_LUMOS")
LOCAL_PROJECT_ROOT = Path(__file__).resolve().parent.parent
BASE_LOC_LUMOS_DIR = (
    REMOTE_BASE_DIR if REMOTE_BASE_DIR.exists() else LOCAL_PROJECT_ROOT.parent
)
PROJECT_ROOT_DIR = (
    REMOTE_BASE_DIR / "lumbar_landmark_dsnt"
    if (REMOTE_BASE_DIR / "lumbar_landmark_dsnt").exists()
    else LOCAL_PROJECT_ROOT
)
DEFAULT_DATASET_ROOT = BASE_LOC_LUMOS_DIR / "dataset"
DEFAULT_RUNS_DIR = PROJECT_ROOT_DIR / "runs"
DEFAULT_SPLITS_DIR = PROJECT_ROOT_DIR / "splits"
DEFAULT_PREPARED_ANNOTATIONS_DIR = PROJECT_ROOT_DIR / "prepared_annotations"
DEFAULT_PREDICTIONS_ROOT = BASE_LOC_LUMOS_DIR


# The 8 vertebral endplate lines to keep from each CSV annotation file:
# Row 0 -> L1a (superior endplate of L1: x1, y1, x2, y2)
# Row 1 -> L1b (inferior endplate of L1: x1, y1, x2, y2)
# Row 2 -> L2a (superior endplate of L2: x1, y1, x2, y2)
# Row 3 -> L2b (inferior endplate of L2: x1, y1, x2, y2)
# Row 4 -> L3a (superior endplate of L3: x1, y1, x2, y2)
# Row 5 -> L3b (inferior endplate of L3: x1, y1, x2, y2)
# Row 6 -> L4a (superior endplate of L4: x1, y1, x2, y2)
# Row 7 -> L4b (inferior endplate of L4: x1, y1, x2, y2)
# (Subsequent rows L5a, L5b, S1a are excluded as specified.)
LINE_NAMES: List[str] = [
    "L1a",
    "L1b",
    "L2a",
    "L2b",
    "L3a",
    "L3b",
    "L4a",
    "L4b",
]
BUU_LA_CORNER_LABELS: List[str] = LINE_NAMES

# 16 Landmark names matching LUMOS LabelMe JSON & report.json schema
LANDMARK_NAMES: List[str] = [
    "L1 top left",      # L1a,1 (x1, y1)
    "L1 top right",     # L1a,2 (x2, y2)
    "L1 bottom left",   # L1b,1 (x1, y1)
    "L1 bottom right",  # L1b,2 (x2, y2)
    "L2 top left",      # L2a,1 (x1, y1)
    "L2 top right",     # L2a,2 (x2, y2)
    "L2 bottom left",   # L2b,1 (x1, y1)
    "L2 bottom right",  # L2b,2 (x2, y2)
    "L3 top left",      # L3a,1 (x1, y1)
    "L3 top right",     # L3a,2 (x2, y2)
    "L3 bottom left",   # L3b,1 (x1, y1)
    "L3 bottom right",  # L3b,2 (x2, y2)
    "L4 top left",      # L4a,1 (x1, y1)
    "L4 top right",     # L4a,2 (x2, y2)
    "L4 bottom left",   # L4b,1 (x1, y1)
    "L4 bottom right",  # L4b,2 (x2, y2)
]

# Short overlay labels matching lumos_vgg16_fpn_dsnt overlay style & BUU-LSPINE notation
LANDMARK_SHORT_LABELS: List[str] = [
    "L1T", "L1T",
    "L1B", "L1B",
    "L2T", "L2T",
    "L2B", "L2B",
    "L3T", "L3T",
    "L3B", "L3B",
    "L4T", "L4T",
    "L4B", "L4B",
]

LANDMARK_BUU_LABELS: List[str] = [
    "L1a,1", "L1a,2",
    "L1b,1", "L1b,2",
    "L2a,1", "L2a,2",
    "L2b,1", "L2b,2",
    "L3a,1", "L3a,2",
    "L3b,1", "L3b,2",
    "L4a,1", "L4a,2",
    "L4b,1", "L4b,2",
]

NUM_LANDMARKS: int = len(LANDMARK_NAMES)  # 16 landmarks (32 coordinates)

# Group indices by vertebra level for per-vertebra evaluation
VERTEBRA_GROUPS: Dict[str, List[int]] = {
    "L1": [0, 1, 2, 3],      # L1a (0, 1), L1b (2, 3)
    "L2": [4, 5, 6, 7],      # L2a (4, 5), L2b (6, 7)
    "L3": [8, 9, 10, 11],    # L3a (8, 9), L3b (10, 11)
    "L4": [12, 13, 14, 15],  # L4a (12, 13), L4b (14, 15)
}

# Colors per vertebra matching lumos_vgg16_fpn_dsnt overlays
VERTEBRA_COLORS_RGB: Dict[str, Tuple[int, int, int]] = {
    "L1": (235, 55, 55),    # Red
    "L2": (245, 160, 20),   # Orange
    "L3": (45, 210, 65),    # Green
    "L4": (55, 135, 250),   # Blue
}

VERTEBRA_COLORS_BGR: Dict[str, Tuple[int, int, int]] = {
    k: (v[2], v[1], v[0]) for k, v in VERTEBRA_COLORS_RGB.items()
}

# Supported Deep CNN & Vision Backbones with FPN + DSNT
SUPPORTED_ARCHITECTURES: Dict[str, str] = {
    "efficientnet_b0": "EfficientNet-B0 (Compound-scaled MBConv + SE attention, ~5.3M params) [Primary Target]",
    "convnext_tiny": "ConvNeXt-Tiny (Modernized 7x7 depthwise ConvNet, ~28.6M params) [Primary Target]",
    "convxnet_tiny": "Alias for ConvNeXt-Tiny (Modernized 7x7 depthwise ConvNet) [Primary Target]",
    "efficientnet_v2_s": "EfficientNetV2-Small (Fused-MBConv + progressive scaling, ~21.5M params) [Recommended Recent]",
    "swin_t": "Swin-Tiny (Hierarchical shifted-window Vision Transformer, ~28.3M params) [Recommended Recent]",
    "densenet121": "DenseNet-121 (Dense multi-scale feature reuse, standard in X-ray analysis, ~8.0M params) [Recommended Recent]",
    "regnet_y_400mf": "RegNetY-400MF (Quantized linear design space + SE, ultra-fast, ~4.3M params) [Recommended Recent]",
    "hrnet_w18": "HRNet-W18 (High-Resolution Network via timm, parallel high-res streams) [Recommended Recent]",
    "convnextv2_tiny": "ConvNeXt-V2-Tiny (FCMAE + Global Response Normalization via timm) [Recommended Recent]",
    "resnet50": "ResNet-50 (Classic residual bottleneck baseline, ~25.6M params) [Previous Baseline]",
    "vgg16": "VGG-16 with BN (Sequential 3x3 conv baseline, ~138M params) [Previous Baseline]",
}
