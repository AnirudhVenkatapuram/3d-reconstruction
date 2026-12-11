#!/bin/bash
#SBATCH -A spinquest_standard
#SBATCH -p gpu
#SBATCH --gres=gpu:1
#SBATCH -c 4
#SBATCH -t 4:00:00
#SBATCH -J 3dgs_repath
#SBATCH -o slurm_logs/%x_%j.out
#SBATCH -e slurm_logs/%x_%j.err
#SBATCH --mem=64G
#
# Rebuild camera path JSON (after fixing build_3dgs_camera_path.py) and render MP4
# without retraining. Uses COLMAP poses + nerfstudio convention + dataparser transforms.
#
#   SCENE_DIR=/scratch/$USER/wriva/vggt_bundles/100pct sbatch sbatch_3dgs_repath_render.slurm

set -euo pipefail

: "${USER:=$(whoami)}"
SCENE_DIR="${SCENE_DIR:?Set SCENE_DIR}"
OUTPUT_GLOB="${OUTPUT_GLOB:-${SCENE_DIR}/gs_outputs_colmap_v2}"
CONFIG="${CONFIG:-$(find "${OUTPUT_GLOB}" -name config.yml 2>/dev/null | sort | tail -1)}"
COLMAP_DIR="${COLMAP_DIR:-${SCENE_DIR}/colmap_proper}"
DOWNSCALE="${DOWNSCALE:-4}"
PATH_STEPS="${PATH_STEPS:-300}"
FLY_SECONDS="${FLY_SECONDS:-15}"
CONDA_ENV="${CONDA_ENV:-ns2}"
CONDA_BASE="${CONDA_BASE:-}"
PYTHONNOUSERSITE="${PYTHONNOUSERSITE:-1}"
SCRIPT_DIR="/home/qzf7nj/nerf/wriva_work/scripts"

echo "=== Job ${SLURM_JOB_ID:-local} host=$(hostname) date=$(date -Is) ==="
echo "SCENE_DIR=${SCENE_DIR} CONFIG=${CONFIG}"

if [[ -z "${CONFIG}" || ! -f "${CONFIG}" ]]; then
  echo "No config.yml under ${OUTPUT_GLOB}" >&2; exit 1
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
module load gcc/11.4.0
module load cuda/12.4.1

CAMERA_PATH="${SCENE_DIR}/camera_path_colmap_3dgs_ns.json"
OUT_MP4="${SCENE_DIR}/colmap_3dgs_flythrough_repath_${SLURM_JOB_ID:-manual}.mp4"

# Use training config so poses match splatfacto exactly (ColmapDataParser train cameras)
python "${SCRIPT_DIR}/render/build_3dgs_camera_path.py" \
  --poses-from-config "${CONFIG}" \
  -o "${CAMERA_PATH}" \
  --steps "${PATH_STEPS}" --seconds "${FLY_SECONDS}" \
  --mode training

echo "Rendering..."
ns-render camera-path \
  --load-config "${CONFIG}" \
  --camera-path-filename "${CAMERA_PATH}" \
  --output-path "${OUT_MP4}" \
  --rendered-output-names rgb

echo "Done. MP4: ${OUT_MP4}"
