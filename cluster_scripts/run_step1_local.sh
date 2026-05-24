#!/bin/bash
# run_step1_local.sh
# Runs model selection locally: step1a (PBE) and step1b (BLYP), each with 9 candidates.
# Usage: bash cluster_scripts/run_step1_local.sh

set -e

echo "=========================================================="
echo "  Step 1a: PBE Model Selection (9 candidates)"
echo "  PBE_TZP -> PBE0_TZP"
echo "=========================================================="
uv run python -m dft_delta_learning.classical_ml.training.nested_cv \
    --config_file_path configs/step1a_pbe_model_selection.json

echo ""
echo "=========================================================="
echo "  Step 1b: BLYP Model Selection (9 candidates)"
echo "  BLYP_TZP -> B3LYP(VWN5)_TZP"
echo "=========================================================="
uv run python -m dft_delta_learning.classical_ml.training.nested_cv \
    --config_file_path configs/step1b_blyp_model_selection.json

echo ""
echo "=========================================================="
echo "  Step 1 complete!"
echo "  Check experiments/step1a_* and experiments/step1b_* for results."
echo ""
echo "  NEXT: Update train_candidates in all step2-5 configs"
echo "  with the winning model from step1 results, then run:"
echo "    bash cluster_scripts/run_step2_local.sh"
echo "=========================================================="
