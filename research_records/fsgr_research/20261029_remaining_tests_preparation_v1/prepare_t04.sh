#!/bin/bash
set -euo pipefail
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4
/home/qzf7nj/.conda/envs/ns2/bin/python /sfs/gpfs/tardis/home/qzf7nj/nerf/local_artifacts/fsgr_research/20261029_remaining_tests_preparation_v1/prepare_t04.py
