#!/bin/bash
#SBATCH --job-name=dl-step1
#SBATCH --account=pmlr_jobs
#SBATCH --time=24:00:00
#SBATCH --ntasks=1
#SBATCH --gpus=1
#SBATCH --open-mode=append
#SBATCH --output=/home/ozimmerma/dft-delta-learning/slurm_dl_step1.out
#SBATCH --error=/home/ozimmerma/dft-delta-learning/slurm_dl_step1.err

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
echo "  DL Step 1a: PBE Model Selection (SchNet)"
echo "  PBE_TZP -> PBE0_TZP"
echo "=========================================================="
python src/dft_delta_learning/deep_learning/train.py \
    --config_file_path configs/dl_step1a_schnet.json

echo ""
echo "=========================================================="
echo "  DL Step 1a: PBE Model Selection (GCN)"
echo "  PBE_TZP -> PBE0_TZP"
echo "=========================================================="
python src/dft_delta_learning/deep_learning/train.py \
    --config_file_path configs/dl_step1a_gcn.json

echo ""
echo "=========================================================="
echo "  DL Step 1a: PBE Model Selection (GINe)"
echo "  PBE_TZP -> PBE0_TZP"
echo "=========================================================="
python src/dft_delta_learning/deep_learning/train.py \
    --config_file_path configs/dl_step1a_gine.json

echo ""
echo "=========================================================="
echo "  DL Step 1b: BLYP Model Selection (SchNet)"
echo "  BLYP_TZP -> B3LYP(VWN5)_TZP"
echo "=========================================================="
python src/dft_delta_learning/deep_learning/train.py \
    --config_file_path configs/dl_step1b_schnet.json

echo ""
echo "=========================================================="
echo "  DL Step 1b: BLYP Model Selection (GCN)"
echo "  BLYP_TZP -> B3LYP(VWN5)_TZP"
echo "=========================================================="
python src/dft_delta_learning/deep_learning/train.py \
    --config_file_path configs/dl_step1b_gcn.json

echo ""
echo "=========================================================="
echo "  DL Step 1b: BLYP Model Selection (GINe)"
echo "  BLYP_TZP -> B3LYP(VWN5)_TZP"
echo "=========================================================="
python src/dft_delta_learning/deep_learning/train.py \
    --config_file_path configs/dl_step1b_gine.json

echo ""
echo "=========================================================="
echo "  DL Step 1 complete!"
echo "  Results in experiments/dl_step1a_* and experiments/dl_step1b_*"
echo ""
echo "  NEXT: Update model configs in dl_step2-5 with"
echo "  winning models from step1, then submit step2 job."
echo "=========================================================="
