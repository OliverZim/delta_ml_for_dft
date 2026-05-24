#!/bin/bash
# sync_to.sh
# Pushes local repo to Euler cluster using rsync.
# Usage: bash cluster_scripts/euler/sync_to.sh

set -e

LOCAL_DIR="."
REMOTE_USER="ozimmerma"
REMOTE_HOST="euler"
REMOTE_DIR="/cluster/home/ozimmerma/dft-delta-learning"

echo "Syncing local -> Euler (${REMOTE_USER}@${REMOTE_HOST}:${REMOTE_DIR})..."

rsync -avz --progress \
    --exclude='.venv/' \
    --exclude='.git/' \
    --exclude='__pycache__/' \
    --exclude='*.pyc' \
    --exclude='*.egg-info/' \
    --exclude='.ipynb_checkpoints/' \
    --exclude='*.log' \
    --exclude='raw_data/' \
    --exclude='experiments/' \
    -e ssh \
    "${LOCAL_DIR}/" \
    "${REMOTE_USER}@${REMOTE_HOST}:${REMOTE_DIR}/"

echo "Setting executable permissions on Euler scripts..."
ssh "${REMOTE_USER}@${REMOTE_HOST}" "chmod +x ${REMOTE_DIR}/cluster_scripts/euler/*.sh ${REMOTE_DIR}/cluster_scripts/euler/*.slurm"
# NOTE: After first setup or when dependencies change, you must manually
# install/update the venv on the cluster. SSH in and run:
#   cd /cluster/home/ozimmerma/dft-delta-learning && uv sync
# (Install uv on the cluster first: curl -LsSf https://astral.sh/uv/install.sh | sh)
echo "Sync complete."
