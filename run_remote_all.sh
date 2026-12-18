#!/bin/bash
set -u
PROJECT_Root="/nas_hcfc/debanshu001/Loc_LUMOS"
CODE_DIR="${PROJECT_Root}/lumbar_landmark_dsnt"
DATASET_ROOT="${PROJECT_Root}/dataset"
SPLITS_DIR="${CODE_DIR}/splits"
PREP_DIR="${CODE_DIR}/prepared_annotations"
RUNS_DIR="${CODE_DIR}/runs"
if [ -x "/home/debanshu001/colab_env/bin/python3" ]; then
    PYTHON="/home/debanshu001/colab_env/bin/python3"
else
    PYTHON="python3"
fi
cd "${CODE_DIR}"
mkdir -p "${RUNS_DIR}" "${SPLITS_DIR}" "${PREP_DIR}"
echo "================================================================================"
echo " LUMOS / BUU-LSPINE Automated Multi-Backbone 150-Epoch Localization Benchmark"
echo " Started at : $(date)"
echo " Python bin : ${PYTHON} ($(${PYTHON} --version 2>&1))"
echo " Code Dir   : ${CODE_DIR}"
echo " Dataset    : ${DATASET_ROOT}"
echo "================================================================================"
# Prepare annotations/splits if not already generated
if [ ! -f "${SPLITS_DIR}/dataset2024_ap_splits.json" ] || [ ! -f "${SPLITS_DIR}/dataset2024_la_splits.json" ]; then
    echo "[Step 1] Preparing BUU-LSPINE 2k AP & LA dataset splits..."
    "${PYTHON}" data/prepare_dataset.py \
        --dataset-root "${DATASET_ROOT}" \
        --output-dir "${PREP_DIR}" \
        --splits-dir "${SPLITS_DIR}" \
        --views ap la \
        --no-export-csvs
fi
MODELS=(
    "convnext_tiny"
    "efficientnet_b0"
    "efficientnet_v2_s"
    "swin_t"
    "densenet121"
    "regnet_y_400mf"
    "hrnet_w18"
    "convnextv2_tiny"
    "resnet50"
    "vgg16"
)
TOTAL_MODELS=${#MODELS[@]}
IDX=0
for ARCH in "${MODELS[@]}"; do
    IDX=$((IDX + 1))
    echo ""
    echo "################################################################################"
    echo " [${IDX}/${TOTAL_MODELS}] BACKBONE: ${ARCH} (AP 150 epochs -> LA 150 epochs)"
    echo " Started at: $(date)"
    echo "################################################################################"
    for VIEW in ap la; do
        echo "--------------------------------------------------------------------------------"
        echo " >>> Running ${ARCH} | View: ${VIEW^^} | Target: 150 Epochs"
        echo "--------------------------------------------------------------------------------"
        "${PYTHON}" train.py \
            --dataset-root "${DATASET_ROOT}" \
            --splits-dir "${SPLITS_DIR}" \
            --output-root "${RUNS_DIR}" \
            --view "${VIEW}" \
            --arch "${ARCH}" \
            --preprocess clahe \
            --epochs 150 \
            --patience 0 \
            --batch-size 16 \
            --img-size 512 \
            --num-workers 4 \
            --resume \
            2>&1 | tee -a "${RUNS_DIR}/train_${ARCH}_${VIEW}_150ep.log"
    done
    "${PYTHON}" summarize_benchmarks.py --runs-dir "${RUNS_DIR}" || true
done
echo ""
echo "================================================================================"
echo " ALL 10 MODELS (AP + LA, 150 EPOCHS EACH) COMPLETED AT: $(date)"
echo "================================================================================"
"${PYTHON}" summarize_benchmarks.py --runs-dir "${RUNS_DIR}"
