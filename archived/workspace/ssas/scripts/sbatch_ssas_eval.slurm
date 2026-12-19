#!/bin/bash
#SBATCH -A spinquest_standard
#SBATCH -p gpu
#SBATCH --gres=gpu:1
#SBATCH -c 2
#SBATCH -t 2:00:00
#SBATCH -J ssas_eval
#SBATCH -o slurm_logs/%x_%j.out
#SBATCH -e slurm_logs/%x_%j.err
#SBATCH --mem=64G
set -euo pipefail
PACK="${PACK:?}"
CONFIG="${CONFIG:?}"
CONDA_ENV="${CONDA_ENV:-ssas}"
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "${CONDA_ENV}"
module load gcc/11.4.0 2>/dev/null || true
module load cuda/12.4.1 2>/dev/null || true
export PYTHONNOUSERSITE=1
mkdir -p "${PACK}/metrics_ssas"
OUT="${PACK}/metrics_ssas/test_${SLURM_JOB_ID:-local}.json"
ssas-eval --load-config "${CONFIG}" --output-json "${OUT}" --split test --tto-steps "${TTO_STEPS:-75}"
ssas-benchmark-report --pack "${PACK}" --track "${TRACK:-cross_altitude}"
