#!/bin/bash
#SBATCH --job-name=dft-step1
#SBATCH --time=4:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem-per-cpu=32G
#SBATCH --open-mode=append
#SBATCH --output=/cluster/home/ozimmerma/dft-delta-learning/slurm_step1_%j.out

set -e

# Prevent thread oversubscription: when n_jobs spawns workers,
# each worker's BLAS/OpenMP calls should stay single-threaded.
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1

cd /cluster/home/ozimmerma/dft-delta-learning
source .venv/bin/activate

echo "=========================================================="
echo "  Step 1a: PBE Model Selection (9 candidates)"
echo "  PBE_TZP -> PBE0_TZP"
echo "=========================================================="
python -m dft_delta_learning.classical_ml.training.nested_cv \
    --config_file_path configs/step1a_pbe_model_selection.json

echo ""
echo "=========================================================="
echo "  Step 1b: BLYP Model Selection (9 candidates)"
echo "  BLYP_TZP -> B3LYP(VWN5)_TZP"
echo "=========================================================="
python -m dft_delta_learning.classical_ml.training.nested_cv \
    --config_file_path configs/step1b_blyp_model_selection.json

echo ""
echo "=========================================================="
echo "  Step 1 complete!"
echo "  Results in experiments/step1a_* and experiments/step1b_*"
echo ""
echo "  NEXT: Update train_candidates in step2-5 configs with"
echo "  winning models, then submit step2 job."
echo "=========================================================="
