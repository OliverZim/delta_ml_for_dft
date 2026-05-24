#!/bin/bash
# submit_step2.sh
# Syncs code to student cluster and submits the DL step 2 SLURM job (Steps 2-5, 16 configs).
# Prerequisite: Update model configs in dl_step2-5 with winning models from step1.
# Usage: bash cluster_scripts/student/submit_step2.sh

set -e

echo "=========================================================="
echo "  IMPORTANT: Update model configs in dl_step2-5 with"
echo "  best model from step1 results before submitting!"
echo "=========================================================="
echo ""
echo "=========================================================="
echo "  Syncing code to student cluster..."
echo "=========================================================="
bash cluster_scripts/student/sync_to.sh

echo ""
echo "=========================================================="
echo "  Submitting DL step 2 job (Steps 2-5, 16 configs)..."
echo "=========================================================="
ssh ozimmerma@student-cluster "cd /home/ozimmerma/dft-delta-learning && sbatch cluster_scripts/student/run_step2.slurm"

echo ""
echo "=========================================================="
echo "  Done! Check job status on cluster:"
echo "    ssh ozimmerma@student-cluster squeue -u ozimmerma"
echo "=========================================================="
