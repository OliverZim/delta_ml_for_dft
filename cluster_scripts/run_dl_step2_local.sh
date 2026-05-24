#!/bin/bash
# run_dl_step2_local.sh
# Runs all 16 DL experiment configs (Steps 2-5) sequentially.
# Prerequisite: Update model configs in dl_step2-5 with winning model from step1.
# Usage: bash cluster_scripts/run_dl_step2_local.sh

set -e

CONFIGS=(
    "dl_step2a_pbe-d_to_pbe0"
    "dl_step2b_blyp-d_to_b3lyp"
    "dl_step2c_lda_to_pbe0"
    "dl_step2d_lda_to_b3lyp"
    "dl_step2e_gfnxtb_to_pbe0"
    "dl_step2f_gfnxtb_to_b3lyp"
    "dl_step3a_pbe_baseline_input"
    "dl_step3b_blyp_baseline_input"
    "dl_step4a_pbe_direct"
    "dl_step4b_blyp_direct"
    "dl_step5a_pbe_sz_to_pbe0_tzp"
    "dl_step5b_pbe0_sz_to_pbe0_tzp"
    "dl_step5c_pbe0_dzp_to_pbe0_tzp"
    "dl_step5d_blyp_sz_to_b3lyp_tzp"
    "dl_step5e_b3lyp_sz_to_b3lyp_tzp"
    "dl_step5f_b3lyp_dzp_to_b3lyp_tzp"
)

TOTAL=${#CONFIGS[@]}
COMPLETED=0

echo "=========================================================="
echo "  Running all ${TOTAL} DL experiment configs (Steps 2-5)"
echo "=========================================================="
echo ""

for CONFIG in "${CONFIGS[@]}"; do
    COMPLETED=$((COMPLETED + 1))
    echo "------------------------------------------------------------"
    echo "[${COMPLETED}/${TOTAL}] Running: ${CONFIG}"
    echo "------------------------------------------------------------"
    uv run python src/dft_delta_learning/deep_learning/train.py \
        --config_file_path "configs/${CONFIG}.json"
    echo "OK: ${CONFIG}"
    echo ""
done

echo "=========================================================="
echo "  All ${TOTAL} DL experiments completed successfully!"
echo "  Check experiments/dl_step2*/ through experiments/dl_step5*/ for results."
echo "=========================================================="
