#!/bin/bash
#SBATCH -A spinquest_standard
#SBATCH -p gpu
#SBATCH --gres=gpu:1
#SBATCH -c 4
#SBATCH -t 4:00:00
#SBATCH -J vggt_inference
#SBATCH -o slurm_logs/%x_%j.out
#SBATCH -e slurm_logs/%x_%j.err
#SBATCH --mem=128G
#
# Run VGGT demo_colmap.py on a prepared image bundle.
#   SCENE_DIR=/scratch/$USER/wriva/vggt_bundles/100pct sbatch this_script.slurm

set -euo pipefail

: "${USER:=$(whoami)}"
SCENE_DIR="${SCENE_DIR:-/scratch/${USER}/wriva/vggt_bundles/100pct}"
VGGT_REPO="${VGGT_REPO:-/scratch/${USER}/vggt}"
CONDA_ENV="${CONDA_ENV:-vggt}"
CONDA_BASE="${CONDA_BASE:-}"
PYTHONNOUSERSITE="${PYTHONNOUSERSITE:-1}"
USE_BA="${USE_BA:-0}"
VGGT_EXTRA_ARGS="${VGGT_EXTRA_ARGS:-}"

echo "=== Job ${SLURM_JOB_ID:-local} host=$(hostname) date=$(date -Is) ==="
echo "SCENE_DIR=${SCENE_DIR}"

if [[ ! -d "${SCENE_DIR}/images" ]]; then
  echo "Missing ${SCENE_DIR}/images — fix SCENE_DIR." >&2
  exit 1
fi

if [[ -z "${CONDA_BASE}" ]]; then
  if command -v conda >/dev/null 2>&1; then
    CONDA_BASE="$(conda info --base)"
  elif [[ -f "${HOME}/miniforge3/etc/profile.d/conda.sh" ]]; then
    CONDA_BASE="${HOME}/miniforge3"
  elif [[ -f "${HOME}/.conda/etc/profile.d/conda.sh" ]]; then
    CONDA_BASE="${HOME}/.conda"
  elif [[ -f "/sfs/weka/applications/202506_build/software/standard/core/miniforge/24.3.0-py3.11/etc/profile.d/conda.sh" ]]; then
    CONDA_BASE="/sfs/weka/applications/202506_build/software/standard/core/miniforge/24.3.0-py3.11"
  else
    echo "CONDA_BASE not set and conda not found." >&2
    exit 1
  fi
fi

source "${CONDA_BASE}/etc/profile.d/conda.sh"
conda activate "${CONDA_ENV}"
echo "conda: ${CONDA_BASE} env=${CONDA_ENV}"
export PYTHONNOUSERSITE

cd "${VGGT_REPO}"

BA_FLAG=""
if [[ "${USE_BA}" == "1" ]]; then
  BA_FLAG="--use_ba --query_frame_num 8 --max_query_pts 8192 --fine_tracking"
  echo "Running VGGT inference WITH BA on ${SCENE_DIR}"
else
  echo "Running VGGT inference (feedforward) on ${SCENE_DIR}"
fi

python demo_colmap.py --scene_dir "${SCENE_DIR}" ${BA_FLAG} ${VGGT_EXTRA_ARGS}

echo "Done. Reconstruction at ${SCENE_DIR}/sparse/"
echo "Point cloud: ${SCENE_DIR}/sparse/points.ply"
