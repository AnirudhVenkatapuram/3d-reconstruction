#!/bin/bash
set -euo pipefail
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4
/home/qzf7nj/.conda/envs/ns2/bin/python /sfs/gpfs/tardis/home/qzf7nj/nerf/github/jhapl-nerf/fsgr/scripts/evaluate_vggt_validation_reference.py --stage /scratch/qzf7nj/wriva/fsgr_research/20261101_vggt_validation_reference_v1 --prepare --submit
