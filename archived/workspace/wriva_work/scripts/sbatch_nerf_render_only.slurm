#!/bin/bash
#SBATCH -A spinquest_standard
#SBATCH -p gpu
#SBATCH --gres=gpu:1
#SBATCH -c 4
#SBATCH -t 12:00:00
#SBATCH -J nerf_render
#SBATCH -o slurm_logs/%x_%j.out
#SBATCH -e slurm_logs/%x_%j.err
#SBATCH --mem=64G
#
# Render NeRF flythrough MP4 from an already-trained model.
#   NERF_PACK=... CONFIG=... sbatch this_script.slurm

set -euo pipefail

: "${USER:=$(whoami)}"
NERF_PACK="${NERF_PACK:-/scratch/${USER}/wriva/wriva_work_exports/t02_v01_s00_input}"
CONFIG="${CONFIG:-$(find "${NERF_PACK}/outputs" -name config.yml 2>/dev/null | sort | tail -1)}"
CONDA_ENV="${CONDA_ENV:-ns2}"
CONDA_BASE="${CONDA_BASE:-}"
PYTHONNOUSERSITE="${PYTHONNOUSERSITE:-1}"
SCRIPT_DIR="/home/qzf7nj/nerf/wriva_work/scripts"
START_I="${START_I:-0}"
END_I="${END_I:--1}"
STEPS="${STEPS:-120}"
FLY_SECONDS="${FLY_SECONDS:-6}"
OUT_MP4="${OUT_MP4:-${NERF_PACK}/renders/flythrough_line_${SLURM_JOB_ID:-manual}.mp4}"

echo "=== Job ${SLURM_JOB_ID:-local} host=$(hostname) date=$(date -Is) ==="
echo "NERF_PACK=${NERF_PACK} CONFIG=${CONFIG}"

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

export NERF_PACK CONFIG START_I END_I STEPS FLY_SECONDS OUT_MP4
mkdir -p "$(dirname "${OUT_MP4}")"

bash "${SCRIPT_DIR}/render_flythrough_line.sh"

echo "Done. MP4: ${OUT_MP4}"
