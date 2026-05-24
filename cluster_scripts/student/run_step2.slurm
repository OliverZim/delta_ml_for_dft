#!/bin/bash
#SBATCH --job-name=dl-step2
#SBATCH --account=pmlr_jobs
#SBATCH --time=48:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gpus=1
#SBATCH --mem=32G
#SBATCH --open-mode=append
#SBATCH --output=/home/ozimmerma/dft-delta-learning/slurm_dl_step2_%j.out
#SBATCH --error=/home/ozimmerma/dft-delta-learning/slurm_dl_step2_%j.err

set -e

cd /home/ozimmerma/dft-delta-learning
echo "=========================================================="
echo "Loading modules"
. /etc/profile.d/modules.sh
module load cuda
echo " Activating virtual environment"
source /work/scratch/ozimmerma/venvs/dft-delta-learning/bin/activate
echo "Virtual environment activated: $(which python)"
echo "=========================================================="

# Force CUDA device for GPU training (overrides auto-detect via env var)
export DFT_DL_DEVICE=cuda

# ---- Environment verification ----
echo "Python: $(which python)"
echo "Python version: $(python --version)"
echo "Device override: $DFT_DL_DEVICE"
python -c "import torch; print(f'torch {torch.__version__}, CUDA: {torch.cuda.is_available()}')"
echo "=========================================================="
echo ""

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
    if python src/dft_delta_learning/deep_learning/train.py \
        --config_file_path "configs/${CONFIG}.json"; then
        echo "OK: ${CONFIG}"
    else
        echo "ERROR: ${CONFIG} failed with exit code $?"
        exit 1
    fi
    echo ""
done

echo "=========================================================="
echo "  All ${TOTAL} DL experiments completed successfully!"
echo "=========================================================="
