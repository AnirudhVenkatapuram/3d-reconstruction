#!/bin/bash
set -euo pipefail
module load gcc/11.4.0
module load cuda/12.8.0
export PATH=/home/qzf7nj/.conda/envs/ns2/bin:"${PATH}"
export PYTHONNOUSERSITE=1
export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4
export TORCH_CUDA_ARCH_LIST=8.6
export MAX_JOBS=4
export HF_HUB_OFFLINE=1
export TORCH_EXTENSIONS_DIR=/home/qzf7nj/nerf/local_artifacts/fsgr_reruns/20261017_corrected_cuda128/torch_extensions
export PYTHONPATH=/sfs/gpfs/tardis/home/qzf7nj/nerf/local_artifacts/fsgr_research/20261027_wriva_rank_t02_seed43_reconstruction_v1/source/repo/fsgr
/home/qzf7nj/.conda/envs/ns2/bin/python /sfs/gpfs/tardis/home/qzf7nj/nerf/local_artifacts/fsgr_research/20261027_wriva_rank_t02_seed43_reconstruction_v1/source/repo/fsgr/scripts/submit_rank_replication.py --launch-continuation /sfs/gpfs/tardis/home/qzf7nj/nerf/local_artifacts/fsgr_research/20261027_wriva_rank_t02_seed43_reconstruction_v1
