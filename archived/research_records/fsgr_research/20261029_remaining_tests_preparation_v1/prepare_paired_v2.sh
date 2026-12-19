#!/bin/bash
set -euo pipefail
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
export PYTHONPATH=/sfs/gpfs/tardis/home/qzf7nj/nerf/github/jhapl-nerf/fsgr
/home/qzf7nj/.conda/envs/ns2/bin/python /sfs/gpfs/tardis/home/qzf7nj/nerf/github/jhapl-nerf/fsgr/scripts/paired_shift_study.py --stage /scratch/qzf7nj/wriva/fsgr_research/20261029_t02_paired_shift_v2 --prepare --submit
