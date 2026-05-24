#!/bin/bash
# sync_from.sh
# Pulls experiment results from Euler cluster to local repo using rsync.
# Usage: bash cluster_scripts/euler/sync_from.sh [step1|step2]
#   step1  — sync only step1 experiment results (experiments/step1*/)
#   step2  — sync only step2-5 experiment results (experiments/step2*/ through step5*/)
#   (empty) — sync all experiment results (full experiments/ directory)

set -e

LOCAL_DIR="."
REMOTE_USER="ozimmerma"
REMOTE_HOST="euler"
REMOTE_DIR="/cluster/home/ozimmerma/dft-delta-learning"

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
    echo "Syncing only step1 experiments..."
    rsync -avz --progress \
        "${EXCLUDE_OPTS[@]}" \
        --include='step1*/' --include='step1*/***' \
        --exclude='*' \
        -e ssh \
        "${REMOTE_USER}@${REMOTE_HOST}:${REMOTE_DIR}/experiments/" \
        "${LOCAL_DIR}/experiments/"
elif [ "$1" == "step2" ]; then
    echo "Syncing only step2-5 experiments..."
    rsync -avz --progress \
        "${EXCLUDE_OPTS[@]}" \
        --include='step2*/' --include='step2*/***' \
        --include='step3*/' --include='step3*/***' \
        --include='step4*/' --include='step4*/***' \
        --include='step5*/' --include='step5*/***' \
        --exclude='*' \
        -e ssh \
        "${REMOTE_USER}@${REMOTE_HOST}:${REMOTE_DIR}/experiments/" \
        "${LOCAL_DIR}/experiments/"
else
    echo "Syncing all experiment results..."
    rsync -avz --progress \
        "${EXCLUDE_OPTS[@]}" \
        -e ssh \
        "${REMOTE_USER}@${REMOTE_HOST}:${REMOTE_DIR}/experiments/" \
        "${LOCAL_DIR}/experiments/"
fi

echo "Sync complete."
