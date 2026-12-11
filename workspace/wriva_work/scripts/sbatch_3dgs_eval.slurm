#!/bin/bash
#SBATCH -A spinquest_standard
#SBATCH -p gpu
#SBATCH --gres=gpu:1
#SBATCH -c 4
#SBATCH -t 1:00:00
#SBATCH -J 3dgs_eval
#SBATCH -o slurm_logs/%x_%j.out
#SBATCH -e slurm_logs/%x_%j.err
#SBATCH --mem=64G

set -euo pipefail

CONFIG="${CONFIG:?Set CONFIG}"
SCENE_DIR="${SCENE_DIR:?Set SCENE_DIR}"
CONDA_ENV="${CONDA_ENV:-ns2}"
CONDA_BASE="${CONDA_BASE:-}"
PYTHONNOUSERSITE="${PYTHONNOUSERSITE:-1}"

echo "=== Job ${SLURM_JOB_ID:-local} host=$(hostname) date=$(date -Is) ==="
echo "CONFIG=${CONFIG} SCENE_DIR=${SCENE_DIR}"

if [[ -z "${CONDA_BASE}" ]]; then
  if command -v conda >/dev/null 2>&1; then
    CONDA_BASE="$(conda info --base)"
  elif [[ -f "/sfs/weka/applications/202506_build/software/standard/core/miniforge/24.3.0-py3.11/etc/profile.d/conda.sh" ]]; then
    CONDA_BASE="/sfs/weka/applications/202506_build/software/standard/core/miniforge/24.3.0-py3.11"
  else
    echo "CONDA_BASE not set and conda not found." >&2; exit 1
  fi
fi

source "${CONDA_BASE}/etc/profile.d/conda.sh"
conda activate "${CONDA_ENV}"
export PYTHONNOUSERSITE
module load gcc/11.4.0
module load cuda/12.4.1

RENDER_DIR="${SCENE_DIR}/eval_renders_${SLURM_JOB_ID:-manual}"
mkdir -p "${RENDER_DIR}"

echo "Rendering training views..."
ns-render dataset \
  --load-config "${CONFIG}" \
  --data "${DATA_DIR:-${SCENE_DIR}/colmap}" \
  --split train \
  --rendered-output-names rgb \
  --output-path "${RENDER_DIR}"

echo "Done. Renders saved to: ${RENDER_DIR}"
ls -lh "${RENDER_DIR}"/train/rgb/ 2>/dev/null | head -10
