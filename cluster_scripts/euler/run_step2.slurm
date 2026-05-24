#!/bin/bash
#SBATCH --job-name=dft-step2
#SBATCH --time=48:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem-per-cpu=32G
#SBATCH --open-mode=append
#SBATCH --output=/cluster/home/ozimmerma/dft-delta-learning/slurm_step2_%j.out

set -e

# Prevent thread oversubscription: when n_jobs spawns workers,
# each worker's BLAS/OpenMP calls should stay single-threaded.
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1

cd /cluster/home/ozimmerma/dft-delta-learning
source .venv/bin/activate

CONFIGS=(
    "step2a_pbe-d_to_pbe0"
    "step2b_blyp-d_to_b3lyp"
    "step2c_lda_to_pbe0"
    "step2d_lda_to_b3lyp"
    "step2e_gfnxtb_to_pbe0"
    "step2f_gfnxtb_to_b3lyp"
    "step2g_pbe_dzp_to_pbe0"
    "step2h_blyp_dzp_to_b3lyp"
    "step3a_pbe_baseline_input"
    "step3b_blyp_baseline_input"
    "step4a_pbe_direct"
    "step4b_blyp_direct"
    "step5a_pbe_sz_to_pbe0_tzp"
    "step5b_pbe0_sz_to_pbe0_tzp"
    "step5c_pbe0_dzp_to_pbe0_tzp"
    "step5d_blyp_sz_to_b3lyp_tzp"
    "step5e_b3lyp_sz_to_b3lyp_tzp"
    "step5f_b3lyp_dzp_to_b3lyp_tzp"
)

TOTAL=${#CONFIGS[@]}
COMPLETED=0

echo "=========================================================="
echo "  Running all ${TOTAL} remaining experiment configs"
echo "=========================================================="
echo ""

for CONFIG in "${CONFIGS[@]}"; do
    COMPLETED=$((COMPLETED + 1))
    echo "------------------------------------------------------------"
    echo "[${COMPLETED}/${TOTAL}] Running: ${CONFIG}"
    echo "------------------------------------------------------------"
    if python -m dft_delta_learning.classical_ml.training.nested_cv \
        --config_file_path "configs/${CONFIG}.json"; then
        echo "OK: ${CONFIG}"
    else
        echo "ERROR: ${CONFIG} failed with exit code $?"
        exit 1
    fi
    echo ""
done

echo "=========================================================="
echo "  All ${TOTAL} experiments completed successfully!"
echo "=========================================================="
