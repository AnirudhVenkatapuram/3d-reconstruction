#!/bin/bash
#SBATCH -A spinquest_standard
#SBATCH -p gpu
#SBATCH --gres=gpu:1
#SBATCH -c 4
#SBATCH -t 4:00:00
#SBATCH -J 3dgs_render
#SBATCH -o slurm_logs/%x_%j.out
#SBATCH -e slurm_logs/%x_%j.err
#SBATCH --mem=64G
#
# Render flythrough MP4 from an already-trained splatfacto (3DGS) model.
#   CONFIG=... CAMERA_PATH=... OUT_MP4=... sbatch this_script.slurm

set -euo pipefail

: "${USER:=$(whoami)}"
CONFIG="${CONFIG:?Set CONFIG to the splatfacto config.yml path}"
CAMERA_PATH="${CAMERA_PATH:?Set CAMERA_PATH to the camera_line_path.json}"
OUT_MP4="${OUT_MP4:-$(dirname "${CONFIG}")/flythrough_3dgs_${SLURM_JOB_ID:-manual}.mp4}"
CONDA_ENV="${CONDA_ENV:-ns2}"
CONDA_BASE="${CONDA_BASE:-}"
PYTHONNOUSERSITE="${PYTHONNOUSERSITE:-1}"

echo "=== Job ${SLURM_JOB_ID:-local} host=$(hostname) date=$(date -Is) ==="
echo "CONFIG=${CONFIG}"
echo "CAMERA_PATH=${CAMERA_PATH}"
echo "OUT_MP4=${OUT_MP4}"

if [[ -z "${CONDA_BASE}" ]]; then
  if command -v conda >/dev/null 2>&1; then
    CONDA_BASE="$(conda info --base)"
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

module load gcc/11.4.0
module load cuda/12.4.1

mkdir -p "$(dirname "${OUT_MP4}")"

echo "Rendering flythrough MP4..."
ns-render camera-path \
  --load-config "${CONFIG}" \
  --camera-path-filename "${CAMERA_PATH}" \
  --output-path "${OUT_MP4}" \
  --rendered-output-names rgb

echo "Done. MP4: ${OUT_MP4}"
