#!/bin/bash
#SBATCH -A spinquest_standard
#SBATCH -p gpu
#SBATCH --gres=gpu:1
#SBATCH -c 4
#SBATCH -t 1:00:00
#SBATCH -J vggt_render
#SBATCH -o slurm_logs/%x_%j.out
#SBATCH -e slurm_logs/%x_%j.err
#SBATCH --mem=32G
#
# Render VGGT point cloud flythrough MP4.
#   SCENE_DIR=/scratch/$USER/wriva/vggt_bundles/100pct \
#   CAMERA_PATH=/scratch/$USER/wriva/wriva_work_exports/t02_v01_s00_input/camera_line_path.json \
#   sbatch this_script.slurm

set -euo pipefail

: "${USER:=$(whoami)}"
SCENE_DIR="${SCENE_DIR:-/scratch/${USER}/wriva/vggt_bundles/100pct}"
CAMERA_PATH="${CAMERA_PATH:-${SCENE_DIR}/vggt_camera_path.json}"
CONDA_ENV="${CONDA_ENV:-vggt}"
CONDA_BASE="${CONDA_BASE:-}"
PYTHONNOUSERSITE="${PYTHONNOUSERSITE:-1}"
PROJECT_ROOT="${PROJECT_ROOT:-/home/qzf7nj/nerf}"

echo "=== Job ${SLURM_JOB_ID:-local} host=$(hostname) date=$(date -Is) ==="
echo "SCENE_DIR=${SCENE_DIR}"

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
export PYTHONNOUSERSITE

OUT_MP4="${SCENE_DIR}/vggt_flythrough_${SLURM_JOB_ID:-manual}.mp4"

python "${PROJECT_ROOT}/github/jhapl-nerf/scripts/vggt/render_mesh_line_mp4.py" \
  "${SCENE_DIR}/sparse/points.ply" \
  "${CAMERA_PATH}" \
  -o "${OUT_MP4}"

echo "Done. MP4: ${OUT_MP4}"
