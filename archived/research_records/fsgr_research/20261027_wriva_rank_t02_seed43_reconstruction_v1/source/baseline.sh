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
/home/qzf7nj/.conda/envs/ns2/bin/python -u /sfs/gpfs/tardis/home/qzf7nj/nerf/local_artifacts/fsgr_research/20261027_wriva_rank_t02_seed43_reconstruction_v1/source/repo/wriva_work/scripts/paper1_v2_run.py --pack /sfs/weka/scratch/qzf7nj/wriva/paper1_v2/splits/t02/reconstruction/100 --output /scratch/qzf7nj/wriva/fsgr_research/20261027_wriva_rank_t02_seed43_reconstruction_v1/base --renderer splatfacto --track reconstruction --pose-source wriva --seed 43 --iterations 30000 --execute --skip-eval
