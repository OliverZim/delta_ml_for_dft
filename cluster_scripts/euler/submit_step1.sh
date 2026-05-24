#!/bin/bash
# submit_step1.sh
# Syncs code to Euler cluster and submits the step1 model selection SLURM job.
# Usage: bash cluster_scripts/euler/submit_step1.sh

set -e

REMOTE_USER="ozimmerma"
REMOTE_HOST="euler"
REMOTE_DIR="/cluster/home/ozimmerma/dft-delta-learning"

echo "=========================================================="
echo "  Step 1: Syncing code to Euler..."
echo "=========================================================="
bash cluster_scripts/euler/sync_to.sh

echo ""
echo "=========================================================="
echo "  Submitting step 1 model selection job..."
echo "=========================================================="
ssh "${REMOTE_USER}@${REMOTE_HOST}" "cd ${REMOTE_DIR} && sbatch cluster_scripts/euler/run_step1.slurm"

echo ""
echo "=========================================================="
echo "  Done! Check job status on cluster:"
echo "    ssh ${REMOTE_USER}@${REMOTE_HOST} squeue -u ${REMOTE_USER}"
echo "=========================================================="
