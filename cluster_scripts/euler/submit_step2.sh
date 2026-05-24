#!/bin/bash
# submit_step2.sh
# Syncs code to Euler cluster and submits the step2 SLURM job (all 16 remaining configs).
# Prerequisite: Update train_candidates in step2-5 configs with winning models from step1.
# Usage: bash cluster_scripts/euler/submit_step2.sh

set -e

REMOTE_USER="ozimmerma"
REMOTE_HOST="euler"
REMOTE_DIR="/cluster/home/ozimmerma/dft-delta-learning"

echo "=========================================================="
echo "  IMPORTANT: Make sure you have updated train_candidates"
echo "  in all step2-5 configs with winning models from step1"
echo "  before submitting!"
echo "=========================================================="
echo ""
echo "  Syncing code to Euler..."
echo "=========================================================="
bash cluster_scripts/euler/sync_to.sh

echo ""
echo "=========================================================="
echo "  Submitting step 2 job (all 16 remaining configs)..."
echo "=========================================================="
ssh "${REMOTE_USER}@${REMOTE_HOST}" "cd ${REMOTE_DIR} && sbatch cluster_scripts/euler/run_step2.slurm"

echo ""
echo "=========================================================="
echo "  Done! Check job status on cluster:"
echo "    ssh ${REMOTE_USER}@${REMOTE_HOST} squeue -u ${REMOTE_USER}"
echo "=========================================================="
