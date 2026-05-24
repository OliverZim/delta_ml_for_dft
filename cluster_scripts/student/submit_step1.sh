#!/bin/bash
# submit_step1.sh
# Syncs code to student cluster and submits the DL step 1 SLURM job.
# Usage: bash cluster_scripts/student/submit_step1.sh

set -e

echo "=========================================================="
echo "  Syncing code to student cluster..."
echo "=========================================================="
bash cluster_scripts/student/sync_to.sh

echo ""
echo "=========================================================="
echo "  Submitting DL step 1 model selection job..."
echo "=========================================================="
ssh ozimmerma@student-cluster "cd /home/ozimmerma/dft-delta-learning && sbatch cluster_scripts/student/run_step1.slurm"

echo ""
echo "=========================================================="
echo "  Done! Check job status on cluster:"
echo "    ssh ozimmerma@student-cluster squeue -u ozimmerma"
echo "=========================================================="
