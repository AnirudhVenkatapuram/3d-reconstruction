#!/bin/bash
#SBATCH -A spinquest_standard
#SBATCH -p gpu
#SBATCH --gres=gpu:1
#SBATCH -c 4
#SBATCH -t 12:00:00
#SBATCH -J nerf_rv2
#SBATCH -o slurm_logs/%x_%j.out
#SBATCH -e slurm_logs/%x_%j.err
#SBATCH --mem=64G
#
# Render NeRF flythrough from a trained model using correct dataparser coords.
#   NERF_PACK=... CONFIG=... sbatch this_script.slurm

set -euo pipefail

: "${USER:=$(whoami)}"
NERF_PACK="${NERF_PACK:?Set NERF_PACK}"
DOWNSCALE="${DOWNSCALE:-8}"
# Longer duration = slower apparent motion (same keyframe interpolation, stretched in time)
PATH_STEPS="${PATH_STEPS:-300}"
FLY_SECONDS="${FLY_SECONDS:-30}"
PATH_ORDER="${PATH_ORDER:-spatial}"
SPATIAL_AXIS="${SPATIAL_AXIS:-pca}"
CONDA_ENV="${CONDA_ENV:-ns2}"
CONDA_BASE="${CONDA_BASE:-}"
PYTHONNOUSERSITE="${PYTHONNOUSERSITE:-1}"
SCRIPT_DIR="/home/qzf7nj/nerf/wriva_work/scripts"

# Find the latest config from the downscaled outputs
OUTPUT_DIR="${NERF_PACK}/outputs_ds${DOWNSCALE}"
CONFIG="${CONFIG:-$(find "${OUTPUT_DIR}" -name config.yml 2>/dev/null | sort | tail -1)}"

echo "=== Job ${SLURM_JOB_ID:-local} host=$(hostname) date=$(date -Is) ==="
echo "NERF_PACK=${NERF_PACK} CONFIG=${CONFIG} DOWNSCALE=${DOWNSCALE} PATH_STEPS=${PATH_STEPS} FLY_SECONDS=${FLY_SECONDS} PATH_ORDER=${PATH_ORDER} SPATIAL_AXIS=${SPATIAL_AXIS}"

if [[ -z "${CONFIG}" || ! -f "${CONFIG}" ]]; then
  echo "No config.yml found in ${OUTPUT_DIR}" >&2; exit 1
fi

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

cd "${NERF_PACK}"
echo "Working directory: $(pwd)"

# Build camera path in the model's coordinate system
DP_TRANSFORMS="$(dirname "${CONFIG}")/dataparser_transforms.json"
CAMERA_PATH="${NERF_PACK}/camera_path_nerf_ds${DOWNSCALE}.json"

echo "Building camera path from transforms.json + dataparser transforms..."
python "${SCRIPT_DIR}/render/build_nerf_camera_path.py" \
  --transforms "${NERF_PACK}/transforms.json" \
  --dataparser-transforms "${DP_TRANSFORMS}" \
  -o "${CAMERA_PATH}" \
  --steps "${PATH_STEPS}" --seconds "${FLY_SECONDS}" --downscale "${DOWNSCALE}" \
  --path-order "${PATH_ORDER}" --spatial-axis "${SPATIAL_AXIS}"

OUT_MP4="${NERF_PACK}/renders/nerf_ds${DOWNSCALE}_flythrough_${SLURM_JOB_ID:-manual}.mp4"
mkdir -p "$(dirname "${OUT_MP4}")"

echo "Rendering flythrough..."
ns-render camera-path \
  --load-config "${CONFIG}" \
  --camera-path-filename "${CAMERA_PATH}" \
  --output-path "${OUT_MP4}" \
  --rendered-output-names rgb

echo "Done. MP4: ${OUT_MP4}"
