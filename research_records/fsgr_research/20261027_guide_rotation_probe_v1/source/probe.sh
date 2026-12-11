#!/bin/bash
set -euo pipefail
module load gcc/11.4.0
module load cuda/12.8.0
export PATH=/home/qzf7nj/.conda/envs/ns2/bin:"${PATH}"
export PYTHONNOUSERSITE=1
export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4
export HF_HUB_OFFLINE=1
export PYTHONPATH=/sfs/gpfs/tardis/home/qzf7nj/nerf/local_artifacts/fsgr_research/20261027_guide_rotation_probe_v1/source/python
/home/qzf7nj/.conda/envs/ns2/bin/python -u /sfs/gpfs/tardis/home/qzf7nj/nerf/local_artifacts/fsgr_research/20261027_guide_rotation_probe_v1/source/scripts/probe_guide_equivariance.py /sfs/gpfs/tardis/home/qzf7nj/nerf/local_artifacts/fsgr_research/20261027_guide_rotation_probe_v1
