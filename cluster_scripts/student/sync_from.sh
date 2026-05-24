#!/bin/bash
# sync_from.sh
# Pulls experiment results from student cluster to local repo using rsync.
# Usage: bash cluster_scripts/student/sync_from.sh [step1|step2]
#   step1  — sync only DL step1 experiment results (experiments/dl_step1*/)
#   step2  — sync only DL step2-5 experiment results (experiments/dl_step2*/ through dl_step5*/)
#   (empty) — sync all experiment results (full experiments/ directory)

set -e

LOCAL_DIR="."
REMOTE_USER="ozimmerma"
REMOTE_HOST="student-cluster"
REMOTE_DIR="/home/ozimmerma/dft-delta-learning"

EXCLUDE_OPTS=(
    --exclude='.venv/'
    --exclude='.git/'
    --exclude='__pycache__/'
    --exclude='*.pyc'
    --exclude='*.egg-info/'
    --exclude='.ipynb_checkpoints/'
    --exclude='*.log'
    --exclude='slurm_*.out'
    --exclude='slurm_*.err'
)

if [ "$1" == "step1" ]; then
    echo "Syncing DL step1 experiments..."
    rsync -avz --progress \
        "${EXCLUDE_OPTS[@]}" \
        --include='dl_step1*/' --include='dl_step1*/***' \
        --exclude='*' \
        -e ssh \
        "${REMOTE_USER}@${REMOTE_HOST}:${REMOTE_DIR}/experiments/" \
        "${LOCAL_DIR}/experiments/"
elif [ "$1" == "step2" ]; then
    echo "Syncing DL step2-5 experiments..."
    rsync -avz --progress \
        "${EXCLUDE_OPTS[@]}" \
        --include='dl_step2*/' --include='dl_step2*/***' \
        --include='dl_step3*/' --include='dl_step3*/***' \
        --include='dl_step4*/' --include='dl_step4*/***' \
        --include='dl_step5*/' --include='dl_step5*/***' \
        --exclude='*' \
        -e ssh \
        "${REMOTE_USER}@${REMOTE_HOST}:${REMOTE_DIR}/experiments/" \
        "${LOCAL_DIR}/experiments/"
else
    echo "Syncing all DL experiment results..."
    rsync -avz --progress \
        "${EXCLUDE_OPTS[@]}" \
        -e ssh \
        "${REMOTE_USER}@${REMOTE_HOST}:${REMOTE_DIR}/experiments/" \
        "${LOCAL_DIR}/experiments/"
fi

echo "Sync complete."
