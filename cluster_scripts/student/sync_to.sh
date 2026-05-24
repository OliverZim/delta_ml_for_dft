#!/bin/bash
# sync_to.sh
# Pushes local repo to student cluster using rsync.
# Usage: bash cluster_scripts/student/sync_to.sh

set -e

LOCAL_DIR="."
REMOTE_USER="ozimmerma"
REMOTE_HOST="student-cluster"
REMOTE_DIR="/home/ozimmerma/dft-delta-learning"

echo "Syncing local -> student-cluster (${REMOTE_USER}@${REMOTE_HOST}:${REMOTE_DIR})..."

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

echo "Setting executable permissions on student cluster scripts..."
ssh "${REMOTE_USER}@${REMOTE_HOST}" "chmod +x ${REMOTE_DIR}/cluster_scripts/student/*.sh ${REMOTE_DIR}/cluster_scripts/student/*.slurm"

echo "Sync complete."
