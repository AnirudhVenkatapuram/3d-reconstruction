#!/bin/bash
#SBATCH --gres=gpu:1
#SBATCH -c 4
#SBATCH -t 2:00:00
#SBATCH -J ssas_pre
#SBATCH -o slurm_logs/%x_%j.out
#SBATCH -e slurm_logs/%x_%j.err
#SBATCH --mem=64G
set -euo pipefail
PACK="${NERF_PACK:-${PACK:?}}"
CONDA_ENV="${CONDA_ENV:-ssas-pre}"
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "${CONDA_ENV}"
export PYTHONNOUSERSITE=1
ssas-precompute-features --pack "${PACK}" --out "${PACK}/ssas_cache"
ssas-precompute-pairs --pack "${PACK}" --cache "${PACK}/ssas_cache"
