#!/bin/bash
set -euo pipefail
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
/home/qzf7nj/.conda/envs/ns2/bin/python /sfs/gpfs/tardis/home/qzf7nj/nerf/github/jhapl-nerf/fsgr/scripts/complete_feature_budget_study.py --stage /scratch/qzf7nj/wriva/fsgr_research/20261029_t02_feature_budget_zero_control_v1 --prepare --submit --zero-combination-control-only
