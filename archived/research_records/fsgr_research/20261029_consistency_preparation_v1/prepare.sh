#!/bin/bash
set -euo pipefail
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4
cd /sfs/gpfs/tardis/home/qzf7nj/nerf/github/jhapl-nerf
export PYTHONPATH=fsgr
/home/qzf7nj/.conda/envs/ns2/bin/python fsgr/scripts/consistency_attention_study.py --prepare
