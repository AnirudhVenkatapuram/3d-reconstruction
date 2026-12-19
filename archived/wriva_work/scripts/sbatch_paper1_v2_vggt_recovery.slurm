#!/bin/bash
set -euo pipefail
cd /home/qzf7nj/nerf/github/jhapl-nerf
export OMP_NUM_THREADS=8
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONUNBUFFERED=1
exec /home/qzf7nj/.conda/envs/ns2/bin/python wriva_work/scripts/paper1_v2_vggt_recovery.py "$@"
