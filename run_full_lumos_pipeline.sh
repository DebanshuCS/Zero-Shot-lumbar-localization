#!/bin/bash
set -e
set -u

PROJECT_ROOT="/nas_hcfc/debanshu001/Loc_LUMOS"
CODE_DIR="${PROJECT_ROOT}/lumbar_landmark_dsnt"
REG_LUMOS_DIR="${PROJECT_ROOT}/lumos_registered"
INFER_LUMOS_DIR="${PROJECT_ROOT}/Inferenced_LUMOS"
RUNS_DIR="${CODE_DIR}/runs"

if [ -x "/home/debanshu001/colab_env/bin/python3" ]; then
    PYTHON="/home/debanshu001/colab_env/bin/python3"
else
    PYTHON="$(command -v python3 || command -v python)"
fi

cd "${CODE_DIR}"
mkdir -p "${INFER_LUMOS_DIR}/AP" "${INFER_LUMOS_DIR}/LAT" "${RUNS_DIR}"

echo "======================================================================================"
echo " FULL LUMOS END-TO-END PIPELINE"
echo "   1. AP & LAT DSNT Landmark Inference (Best Model: efficientnet_b0)"
echo "   2. Implant & Bone Cement Screening (implant_screen_v6.py -> skip_coordinates.csv)"
echo "   3. Separate AP & LAT Localizer Fine-Tuning on Clean LUMOS Ground-Truth CSVs"
echo "   4. Picture-Based Vertebra Segmentation via GrabCut (AP & LAT Clean Crops)"
echo "   5. Per-Vertebra Clean Training & Per-Patient Osteoporosis/Osteopenia/Normal Prediction"
echo " Started at : $(date)"
echo " Python bin : ${PYTHON} ($(${PYTHON} --version 2>&1))"
echo " Output Dir : ${INFER_LUMOS_DIR}"
echo "======================================================================================"

# Stage 1 & 2: AP & LAT DSNT Inference + Implant/Cement Screening (v6) + Skip/Clean CSVs
echo ""
echo ">>> [Stage 1 & 2] Running AP & LAT Inference + implant_screen_v6.py..."
"${PYTHON}" run_lumos_ap_lat_pipeline.py \
    --registered-root "${REG_LUMOS_DIR}" \
    --output-root "${INFER_LUMOS_DIR}" \
    --runs-dir "${RUNS_DIR}" \
    --arch efficientnet_b0

# Stage 2b: Fine-tune separate AP and LAT Localizers on Clean LUMOS Ground-Truth CSVs using best.pt
echo ""
echo ">>> [Stage 2b] Fine-Tuning Separate AP & LAT Localizers on Clean LUMOS CSV Ground-Truths..."
AP_BEST_CKPT="${RUNS_DIR}/dataset2024_ap_efficientnet_b0_fpn_dsnt/best.pt"
LA_BEST_CKPT="${RUNS_DIR}/dataset2024_la_efficientnet_b0_fpn_dsnt/best.pt"

if [ -f "${AP_BEST_CKPT}" ] && [ -f "${INFER_LUMOS_DIR}/clean_localization_gt/splits/ap_splits.json" ]; then
    "${PYTHON}" train.py \
        --dataset-root "${INFER_LUMOS_DIR}/clean_localization_gt" \
        --splits-dir "${INFER_LUMOS_DIR}/clean_localization_gt/splits" \
        --output-root "${INFER_LUMOS_DIR}/localized_models" \
        --run-name "lumos_clean_ap_efficientnet_b0_fpn_dsnt" \
        --view ap \
        --arch efficientnet_b0 \
        --pretrained-ckpt "${AP_BEST_CKPT}" \
        --epochs 50 \
        --patience 15 \
        --batch-size 16 \
        --lr 1e-4 \
        --img-size 512 \
        --num-workers 4
fi

if [ -f "${LA_BEST_CKPT}" ] && [ -f "${INFER_LUMOS_DIR}/clean_localization_gt/splits/la_splits.json" ]; then
    "${PYTHON}" train.py \
        --dataset-root "${INFER_LUMOS_DIR}/clean_localization_gt" \
        --splits-dir "${INFER_LUMOS_DIR}/clean_localization_gt/splits" \
        --output-root "${INFER_LUMOS_DIR}/localized_models" \
        --run-name "lumos_clean_lat_efficientnet_b0_fpn_dsnt" \
        --view la \
        --arch efficientnet_b0 \
        --pretrained-ckpt "${LA_BEST_CKPT}" \
        --epochs 50 \
        --patience 15 \
        --batch-size 16 \
        --lr 1e-4 \
        --img-size 512 \
        --num-workers 4
fi

# Stage 3: Picture-Based Localization & Segmentation via GrabCut (AP & LAT)
echo ""
echo ">>> [Stage 3] Running GrabCut Vertebra Segmentation on AP & LAT..."
"${PYTHON}" grabcut_lumos_segmentation.py \
    --inferenced-root "${INFER_LUMOS_DIR}" \
    --crop-size 224 \
    --grabcut-iters 5

# Stage 4: Train on Clean Per-Vertebra GrabCut Crops & Predict Per-Patient Osteoporosis/Osteopenia/Normal
echo ""
echo ">>> [Stage 4] Training Per-Vertebra Clean Classifier & Predicting Per-Patient Osteoporosis/Osteopenia/Normal..."
"${PYTHON}" train_predict_osteoporosis.py \
    --inferenced-root "${INFER_LUMOS_DIR}" \
    --arch efficientnet_b0 \
    --epochs 60 \
    --batch-size 32 \
    --img-size 224

echo ""
echo "======================================================================================"
echo " ALL LUMOS PIPELINE STAGES COMPLETED SUCCESSFULLY AT: $(date)"
echo " Outputs Located In: ${INFER_LUMOS_DIR}"
echo "======================================================================================"
