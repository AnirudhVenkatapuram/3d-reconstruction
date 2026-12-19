#!/bin/bash
#SBATCH -A spinquest_standard
#SBATCH -p gpu
#SBATCH --gres=gpu:1
#SBATCH -c 4
#SBATCH -t 2:00:00
#SBATCH -J ssas_pre
#SBATCH -o slurm_logs/%x_%j.out
#SBATCH -e slurm_logs/%x_%j.err
#SBATCH --mem=64G
set -euo pipefail
PACK="${NERF_PACK:-${PACK:?}}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
# shellcheck source=../env/scratch_paths.sh
source "${SCRIPT_DIR}/env/scratch_paths.sh"
CONDA_ENV="${CONDA_ENV:-ssas-pre}"
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "${CONDA_ENV}"
module load gcc/11.4.0 2>/dev/null || true
module load cuda/12.4.1 2>/dev/null || true
export PYTHONNOUSERSITE=1
ssas-precompute-features --pack "${PACK}" --out "${PACK}/ssas_cache"
ssas-precompute-pairs --pack "${PACK}" --cache "${PACK}/ssas_cache"
