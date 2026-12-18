# Lumbar Spine Landmark Localization (Backbone + FPN + DSNT)

End-to-end differentiable anatomical landmark localizer for **AP** (`dataset/AP`) and **LA / LAT** (`dataset/LA`) lumbar spine radiographs (`dataset2024` / BUU-LSPINE) and inference on the **LUMOS** dataset.

---

## 1. Project Folder Structure

```text
Loc_LUMOS/
├── dataset/                        # dataset2024: AP (~2,000 jpg+csv) & LA (~2,000 jpg+csv)
├── dsntnn/                         # Original dsntnn reference folder
├── lumos_vgg16_fpn_dsnt/           # Previous VGG16 + FPN + DSNT predictions on LUMOS
└── lumbar_landmark_dsnt/           # <--- Structured Codebase Folder
    ├── configs/
    │   └── default_config.py       # L1a-L4b (16 landmarks) schema, colors, & model registry
    ├── data/
    │   ├── csv_parser.py           # Pure CSV parser (keeps ONLY L1a..L4b)
    │   ├── preprocessing.py        # Radiographic preprocessing: Percentile Intensity Clip, CLAHE, Denoise, Gamma, Unsharp, Multi-Channel
    │   ├── dataset2024.py          # PyTorch Dataset & DataLoader with RadiographPreprocessor & geometric/photometric augmentations
    │   └── prepare_dataset.py      # Dataset verifier, filtered CSV exporter & train/val/test splitter
    ├── dsntnn/
    │   └── __init__.py             # Differentiable Spatial-to-Numerical Transform (DSNT2D module + losses)
    ├── models/
    │   ├── backbones.py            # EfficientNet-B0, ConvNeXt-Tiny, EfficientNetV2-S, Swin-T, DenseNet121, HRNet, ResNet50, VGG16
    │   ├── fpn.py                  # Multi-scale Feature Pyramid Network (FPN) neck (stride 4 fusion)
    │   └── localizer.py            # End-to-end Backbone + FPN + Heatmap Head + DSNT2D network
    ├── utils/
    │   ├── losses.py               # DSNT Composite Loss (Euclidean MRE + JS/KL Gaussian Regularization + Wing Loss)
    │   ├── metrics.py              # MRE (normalized & pixel), SDR/PCK accuracy, Endplate Angle MAE
    │   └── visualization.py        # LabelMe 5.2.1 JSON & annotated *_overlay.png generator
    ├── train.py                    # Training & validation script for AP and LA views
    ├── evaluate.py                 # Standalone evaluation script (MRE, SDR, PCK, per-vertebra/per-line breakdown)
    ├── infer_lumos.py              # Localizer inference script for LUMOS dataset
    └── requirements.txt
```

---

## 2. Ground Truth Parsing (`L1a` – `L4b` Only)

In `dataset/AP` (`*0.jpg`, `*0.csv`) and `dataset/LA` (`*1.jpg`, `*1.csv`), each CSV file contains rows of `x1, y1, x2, y2, class`.
`data/dataset2024.py` (`parse_buu_csv_l1_to_l4`) reads each CSV file and keeps **ONLY** the first 8 vertebral endplate rows:

| CSV Row | Endplate Line | Endpoint 1 `(x1, y1)` | Endpoint 2 `(x2, y2)` | LUMOS JSON Labels |
| :--- | :--- | :--- | :--- | :--- |
| Row 1 | **L1a** | `L1a,1` | `L1a,2` | `L1 top left`, `L1 top right` |
| Row 2 | **L1b** | `L1b,1` | `L1b,2` | `L1 bottom left`, `L1 bottom right` |
| Row 3 | **L2a** | `L2a,1` | `L2a,2` | `L2 top left`, `L2 top right` |
| Row 4 | **L2b** | `L2b,1` | `L2b,2` | `L2 bottom left`, `L2 bottom right` |
| Row 5 | **L3a** | `L3a,1` | `L3a,2` | `L3 top left`, `L3 top right` |
| Row 6 | **L3b** | `L3b,1` | `L3b,2` | `L3 bottom left`, `L3 bottom right` |
| Row 7 | **L4a** | `L4a,1` | `L4a,2` | `L4 top left`, `L4 top right` |
| Row 8 | **L4b** | `L4b,1` | `L4b,2` | `L4 bottom left`, `L4 bottom right` |

*(Rows `L5a`, `L5b`, and `S1a` are automatically excluded.)*

---

## 3. Recent Preferred Models Implemented (`--arch`)

| Architecture Flag (`--arch`) | Family | Params | Why Preferred for Lumbar Spine Landmark Localization |
| :--- | :--- | :--- | :--- |
| `efficientnet_b0` | EfficientNet | ~5.3M | **Required target.** Inverted residual MBConv blocks + Squeeze-and-Excitation (SE) channel attention capture subtle cortical bone edges with high parameter efficiency. |
| `convnext_tiny` *(or `convxnet_tiny`)* | ConvNeXt | ~28.6M | **Required target.** Modernized pure ConvNet with $7\times 7$ depthwise convolutions providing a large receptive field to resolve global vertebral ordering (L1 vs L4). |
| `efficientnet_v2_s` | EfficientNetV2 | ~21.5M | Fused-MBConv in early high-resolution stages ($C_2, C_3$) yields sharper cortical corner localization and faster convergence than B0. |
| `swin_t` | Vision Transformer | ~28.3M | Shifted-window hierarchical self-attention models long-range anatomical dependencies along the spinal column while preserving pyramid features for FPN. |
| `hrnet_w18` *(via `timm`)* | High-Resolution Net | ~9.6M | Maintains parallel high-resolution representations throughout the entire network without losing spatial precision before DSNT. |
| `convnextv2_tiny` *(via `timm`)* | ConvNeXt-V2 | ~28.6M | Adds Global Response Normalization (GRN) and FCMAE self-supervised pretraining, preventing feature collapse in low-contrast X-rays. |
| `densenet121` | DenseNet | ~8.0M | Standard backbone in medical chest/spine radiography (e.g., CheXNet); dense feature reuse across layers preserves fine edge gradients. |
| `regnet_y_400mf` | RegNetY | ~4.3M | Lightweight regularized design space with SE blocks; ideal for fast ablation studies and low-latency clinical deployment. |
| `resnet50` / `vgg16` | Classic CNNs | 25.6M / 138M | Included for direct benchmark comparison against your prior VGG16 and ResNet50 FPN+DSNT runs. |

---

## 4. Loss Function & Evaluation Metrics

### Training Loss (`DSNTLandmarkLoss` in `utils/losses.py`)
$$\mathcal{L}_{\text{total}} = \mathcal{L}_{\text{Euclidean}}(\hat{\mu}, \mu^*) + \lambda_{\text{reg}} \, D_{\text{JS}}\!\left(H \,\|\, \mathcal{N}(\mu^*, \sigma_t^2)\right) + \lambda_{\text{wing}} \, \mathcal{L}_{\text{Wing}}(\hat{\mu}, \mu^*)$$
- **Euclidean Loss ($\mathcal{L}_{\text{Euclidean}}$)**: Direct differentiable radial L2 distance in DSNT coordinate space.
- **Jensen-Shannon Regularization ($D_{\text{JS}}$)**: Forces the spatial softmax heatmap $H$ to form a clean unimodal Gaussian ($\sigma_t = 1.5\text{ px}$) centered at the true landmark.
- **Wing Loss ($\mathcal{L}_{\text{Wing}}$)**: Boosts gradient magnitude on small sub-pixel errors for sharper corner placement.

### Evaluation Metrics (`LandmarkEvaluator` in `utils/metrics.py`)
1. **Mean Radial Error (MRE)**:
   - `val_mre`: Normalized $[0, 1]$ radial error (directly comparable to `"val_mre": 0.01516` in `lumos_vgg16_fpn_dsnt/report.json`).
   - `mre_orig_px` $\pm$ `std_orig_px` & `median_orig_px`: Radial error in original radiograph pixel resolution.
2. **Localization Accuracy — SDR / PCK**:
   - **Normalized SDR** (resolution-independent): `SDR@0.5%`, `SDR@1.0%`, `SDR@1.5%`, `SDR@2.0%`, `SDR@3.0%` of image dimensions.
   - **Original Pixel PCK**: `PCK@10px`, `PCK@20px`, `PCK@30px`, `PCK@40px`.
3. **Clinical Endplate Angle MAE (°)**:
   - Mean absolute angular error (in degrees) of the 8 vertebral endplate lines (`L1a..L4b`), directly measuring suitability for Cobb angle and spondylolisthesis analysis.

---

## 5. Commands to Run

All commands below are run from `/nas_hcfc/debanshu001/Loc_LUMOS/lumbar_landmark_dsnt` (or locally from `C:\Users\deban\OneDrive\Desktop\Loc_LUMOS\lumbar_landmark_dsnt`):

```bash
cd /nas_hcfc/debanshu001/Loc_LUMOS/lumbar_landmark_dsnt
```

### Step 1: Prepare & Verify `dataset2024` (AP & LA CSVs $\rightarrow$ `L1a..L4b` Splits)
```bash
python3 data/prepare_dataset.py \
  --dataset-root /nas_hcfc/debanshu001/Loc_LUMOS/dataset \
  --output-dir /nas_hcfc/debanshu001/Loc_LUMOS/lumbar_landmark_dsnt/prepared_annotations \
  --splits-dir /nas_hcfc/debanshu001/Loc_LUMOS/lumbar_landmark_dsnt/splits \
  --views ap la
```

### Step 2: Train EfficientNet-B0 and ConvNeXt-Tiny (+ FPN + DSNT) on LA and AP Views
```bash
# 1. Train EfficientNet-B0 + FPN + DSNT on LA (Lateral) view
python3 train.py --dataset-root /nas_hcfc/debanshu001/Loc_LUMOS/dataset --output-root /nas_hcfc/debanshu001/Loc_LUMOS/lumbar_landmark_dsnt/runs --view la --arch efficientnet_b0 --epochs 50 --batch-size 16 --img-size 512

# 2. Train EfficientNet-B0 + FPN + DSNT on AP view
python3 train.py --dataset-root /nas_hcfc/debanshu001/Loc_LUMOS/dataset --output-root /nas_hcfc/debanshu001/Loc_LUMOS/lumbar_landmark_dsnt/runs --view ap --arch efficientnet_b0 --epochs 50 --batch-size 16 --img-size 512

# 3. Train ConvNeXt-Tiny (convxnet_tiny) + FPN + DSNT on LA (Lateral) view
python3 train.py --dataset-root /nas_hcfc/debanshu001/Loc_LUMOS/dataset --output-root /nas_hcfc/debanshu001/Loc_LUMOS/lumbar_landmark_dsnt/runs --view la --arch convnext_tiny --epochs 50 --batch-size 16 --img-size 512

# 4. Train ConvNeXt-Tiny (convxnet_tiny) + FPN + DSNT on AP view
python3 train.py --dataset-root /nas_hcfc/debanshu001/Loc_LUMOS/dataset --output-root /nas_hcfc/debanshu001/Loc_LUMOS/lumbar_landmark_dsnt/runs --view ap --arch convnext_tiny --epochs 50 --batch-size 16 --img-size 512

# (Optional) Train both AP and LA sequentially with a single command:
python3 train.py --dataset-root /nas_hcfc/debanshu001/Loc_LUMOS/dataset --output-root /nas_hcfc/debanshu001/Loc_LUMOS/lumbar_landmark_dsnt/runs --view both --arch efficientnet_b0 --epochs 50 --batch-size 16
```

### Step 3: Evaluate Checkpoint (MRE, SDR/PCK Accuracy, Per-Vertebra & Per-Line Table)
```bash
# Evaluate EfficientNet-B0 on LA test split
python3 evaluate.py --checkpoint /nas_hcfc/debanshu001/Loc_LUMOS/lumbar_landmark_dsnt/runs/dataset2024_la_efficientnet_b0_fpn_dsnt/best.pt --dataset-root /nas_hcfc/debanshu001/Loc_LUMOS/dataset --view la --split test

# Evaluate ConvNeXt-Tiny on LA test split
python3 evaluate.py --checkpoint /nas_hcfc/debanshu001/Loc_LUMOS/lumbar_landmark_dsnt/runs/dataset2024_la_convnext_tiny_fpn_dsnt/best.pt --dataset-root /nas_hcfc/debanshu001/Loc_LUMOS/dataset --view la --split test

# Evaluate ConvNeXt-Tiny on AP test split
python3 evaluate.py --checkpoint /nas_hcfc/debanshu001/Loc_LUMOS/lumbar_landmark_dsnt/runs/dataset2024_ap_convnext_tiny_fpn_dsnt/best.pt --dataset-root /nas_hcfc/debanshu001/Loc_LUMOS/dataset --view ap --split test
```

### Step 4: Re-Run Localizer Inference on LUMOS Dataset
```bash
# Run EfficientNet-B0 localizer on LUMOS Lateral images (outputs LabelMe JSONs, *_overlay.png, and report.json)
python3 infer_lumos.py \
  --checkpoint /nas_hcfc/debanshu001/Loc_LUMOS/lumbar_landmark_dsnt/runs/dataset2024_la_efficientnet_b0_fpn_dsnt/best.pt \
  --source <PATH_TO_LUMOS_IMAGES> \
  --output /nas_hcfc/debanshu001/Loc_LUMOS/lumos_efficientnet_b0_fpn_dsnt \
  --view la

# Run ConvNeXt-Tiny localizer on LUMOS Lateral images
python3 infer_lumos.py \
  --checkpoint /nas_hcfc/debanshu001/Loc_LUMOS/lumbar_landmark_dsnt/runs/dataset2024_la_convnext_tiny_fpn_dsnt/best.pt \
  --source <PATH_TO_LUMOS_IMAGES> \
  --output /nas_hcfc/debanshu001/Loc_LUMOS/lumos_convnext_tiny_fpn_dsnt \
  --view la
```
---

## 6. Radiographic Preprocessing Pipeline (`data/preprocessing.py`)

Configured via `--preprocess {clahe, multichannel, full, intensity, none}` in `train.py`, `evaluate.py`, and `infer_lumos.py` (and saved inside `best.pt` so inference automatically matches training):

1. **Percentile Intensity Clipping & Min-Max Normalization (`percentile_intensity_normalize`)**: Clips extreme radiographic artifacts (collimation borders, lead markers) to $[p_{\text{low}}, p_{\text{high}}] = [1\%, 99\%]$ and rescales to $[0, 255]$.
2. **CLAHE (`apply_clahe`)**: Contrast Limited Adaptive Histogram Equalization (`clipLimit=2.0`, `tileGridSize=(8, 8)`) to enhance local cortical bone boundaries in L1–L4 across varying soft-tissue attenuation.
3. **Edge-Preserving Denoising (`apply_denoise`)**: Bilateral filtering (`d=5, sigmaColor=25, sigmaSpace=25`) to suppress X-ray quantum mottle without blurring vertebral endplates.
4. **Gamma Windowing (`apply_gamma_correction`) & Unsharp Masking (`apply_unsharp_mask`)**: Sharpens cortical endplate lines (`L1a..L4b`) and anterior/posterior corners.
5. **Multi-Channel Diagnostic Stacking (`--preprocess multichannel`)**: Stacks `[Ch0: Intensity Normalized, Ch1: CLAHE, Ch2: Gamma + Unsharp Cortical Edge]` into the 3-channel input expected by pretrained CNN backbones.

---

## 7. Key Research References for Further Study

1. **DSNT (Differentiable Spatial to Numerical Transform)**:
   - Nibali, A., He, Z., Morgan, S., & Prendergast, L. (2018). *"Numerical Coordinate Regression with Convolutional Neural Networks."* arXiv:1801.07372.
2. **BUU-LSPINE (`dataset2024`) Dataset & Lumbar Vertebrae Localization**:
   - Klinwichit, P., Yookwan, W., Limchareon, S., Chinnasarn, K., Jang, J.-S., & Onuean, A. (2023). *"BUU-LSPINE: A Thai Open Lumbar Spine Dataset for Spondylolisthesis Detection."* Applied Sciences, 13(15), 8646.
3. **CLAHE & Medical Radiograph Contrast Enhancement**:
   - Zuiderveld, K. (1994). *"Contrast Limited Adaptive Histogram Equalization."* In *Graphics Gems IV* (pp. 474–485). Academic Press. (Foundational formulation after Pizer et al., *Computer Vision, Graphics, and Image Processing*, 1987).
4. **Feature Pyramid Networks (FPN) & Modern ConvNet Backbones (`EfficientNet` / `ConvNeXt`)**:
   - Lin, T.-Y., Dollár, P., Girshick, R., He, K., Hariharan, B., & Belongie, S. (2017). *"Feature Pyramid Networks for Object Detection."* In *Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)* (pp. 2117–2125).
   - Liu, Z., Mao, H., Wu, C.-Y., Feichtenhofer, C., Darrell, T., & Xie, S. (2022). *"A ConvNet for the 2020s."* In *Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)* (pp. 11976–11986).
5. **Deep Learning for Automated Lumbar Spine Landmark Localization & Clinical Measurement**:
   - Galbusera, F., Niemeyer, F., Wilke, H.-J., Bassani, T., Casaroli, G., Anania, C., Costa, F., Brayda-Bruno, M., & Sconfienza, L. M. (2019). *"Fully automated radiological analysis of spinal disorders and deformities: a deep learning approach."* *European Spine Journal*, 28(5), 951–960.

