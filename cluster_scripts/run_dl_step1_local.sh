#!/bin/bash
# run_dl_step1_local.sh
# Runs DL Step 1 model selection configs sequentially: step1a (PBE) and step1b (BLYP),
# each with SchNet, GCN, and GINe models.
# Usage: bash cluster_scripts/run_dl_step1_local.sh

set -e

echo "=========================================================="
echo "  DL Step 1a: PBE Model Selection (SchNet)"
echo "  PBE_TZP -> PBE0_TZP"
echo "=========================================================="
uv run python src/dft_delta_learning/deep_learning/train.py \
    --config_file_path configs/dl_step1a_schnet.json

echo ""
echo "=========================================================="
echo "  DL Step 1a: PBE Model Selection (GCN)"
echo "  PBE_TZP -> PBE0_TZP"
echo "=========================================================="
uv run python src/dft_delta_learning/deep_learning/train.py \
    --config_file_path configs/dl_step1a_gcn.json

echo ""
echo "=========================================================="
echo "  DL Step 1a: PBE Model Selection (GINe)"
echo "  PBE_TZP -> PBE0_TZP"
echo "=========================================================="
uv run python src/dft_delta_learning/deep_learning/train.py \
    --config_file_path configs/dl_step1a_gine.json

echo ""
echo "=========================================================="
echo "  DL Step 1b: BLYP Model Selection (SchNet)"
echo "  BLYP_TZP -> B3LYP(VWN5)_TZP"
echo "=========================================================="
uv run python src/dft_delta_learning/deep_learning/train.py \
    --config_file_path configs/dl_step1b_schnet.json

echo ""
echo "=========================================================="
echo "  DL Step 1b: BLYP Model Selection (GCN)"
echo "  BLYP_TZP -> B3LYP(VWN5)_TZP"
echo "=========================================================="
uv run python src/dft_delta_learning/deep_learning/train.py \
    --config_file_path configs/dl_step1b_gcn.json

echo ""
echo "=========================================================="
echo "  DL Step 1b: BLYP Model Selection (GINe)"
echo "  BLYP_TZP -> B3LYP(VWN5)_TZP"
echo "=========================================================="
uv run python src/dft_delta_learning/deep_learning/train.py \
    --config_file_path configs/dl_step1b_gine.json

echo ""
echo "=========================================================="
echo "  DL Step 1 complete!"
echo "  Check experiments/dl_step1a_* and experiments/dl_step1b_* for results."
echo ""
echo "  NEXT: Update model configs in dl_step2-5 with the best"
echo "  model from step1 results, then run:"
echo "    bash cluster_scripts/run_dl_step2_local.sh"
echo "=========================================================="
