#!/bin/bash
#SBATCH -A spinquest_standard
#SBATCH -p gpu
#SBATCH --gres=gpu:1
#SBATCH -c 4
#SBATCH -t 4:00:00
#SBATCH -J 3dgs_v2
#SBATCH -o slurm_logs/%x_%j.out
#SBATCH -e slurm_logs/%x_%j.err
#SBATCH --mem=64G
#
# Re-train splatfacto on VGGT COLMAP output with tuned parameters:
#   - Camera optimizer (SO3xR3) to refine VGGT's approximate poses
#   - Random initialization with 200K points to supplement sparse VGGT points
#   - Aggressive cull-scale-thresh to prune elongated Gaussians
#
#   SCENE_DIR=/scratch/$USER/wriva/vggt_bundles/100pct sbatch this_script.slurm

set -euo pipefail

: "${USER:=$(whoami)}"
SCENE_DIR="${SCENE_DIR:-/scratch/${USER}/wriva/vggt_bundles/100pct}"
MAX_ITER="${MAX_ITER:-30000}"
DOWNSCALE="${DOWNSCALE:-4}"
CONDA_ENV="${CONDA_ENV:-ns2}"
CONDA_BASE="${CONDA_BASE:-}"
PYTHONNOUSERSITE="${PYTHONNOUSERSITE:-1}"
SCRIPT_DIR="/home/qzf7nj/nerf/wriva_work/scripts"

echo "=== Job ${SLURM_JOB_ID:-local} host=$(hostname) date=$(date -Is) ==="
echo "SCENE_DIR=${SCENE_DIR} MAX_ITER=${MAX_ITER} DOWNSCALE=${DOWNSCALE}"

# --- Ensure COLMAP symlinks exist ---
COLMAP_DIR="${SCENE_DIR}/colmap"
mkdir -p "${COLMAP_DIR}/sparse/0"
for f in cameras.bin images.bin points3D.bin; do
  ln -sf "${SCENE_DIR}/sparse/${f}" "${COLMAP_DIR}/sparse/0/${f}"
done
if [[ -L "${COLMAP_DIR}/images" ]]; then rm "${COLMAP_DIR}/images"; fi
ln -sfn "${SCENE_DIR}/images" "${COLMAP_DIR}/images"

# --- Conda ---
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

OUTPUT_DIR="${SCENE_DIR}/gs_outputs_v2"

echo "Training splatfacto v2 (${MAX_ITER} iters, downscale=${DOWNSCALE})"
echo "  Camera optimizer: SO3xR3, random-init: 200000, cull-scale-thresh: 0.3"

echo y | ns-train splatfacto \
  --max-num-iterations "${MAX_ITER}" \
  --viewer.quit-on-train-completion True \
  --vis tensorboard \
  --output-dir "${OUTPUT_DIR}" \
  --pipeline.model.camera-optimizer.mode SO3xR3 \
  --pipeline.model.random-init True \
  --pipeline.model.num-random 200000 \
  --pipeline.model.cull-scale-thresh 0.3 \
  colmap --data "${COLMAP_DIR}" \
  --downscale-factor "${DOWNSCALE}" \
  --colmap-path sparse/0 \
  --images-path images

# --- Build camera path in model's coordinate system ---
CONFIG="$(find "${OUTPUT_DIR}" -name config.yml 2>/dev/null | sort | tail -1)"
if [[ -z "${CONFIG}" || ! -f "${CONFIG}" ]]; then
  echo "No config.yml found — training may have failed." >&2; exit 2
fi
echo "Config: ${CONFIG}"

DP_TRANSFORMS="$(dirname "${CONFIG}")/dataparser_transforms.json"
CAMERA_PATH="${SCENE_DIR}/camera_path_3dgs_v2.json"

echo "Building camera path from training views..."
python "${SCRIPT_DIR}/render/build_3dgs_camera_path.py" \
  --sparse-dir "${COLMAP_DIR}/sparse/0" \
  --dataparser-transforms "${DP_TRANSFORMS}" \
  -o "${CAMERA_PATH}" \
  --steps 300 --seconds 15 --mode training --downscale "${DOWNSCALE}"

# --- Render flythrough ---
OUT_MP4="${SCENE_DIR}/vggt_3dgs_v2_flythrough_${SLURM_JOB_ID:-manual}.mp4"
echo "Rendering flythrough..."
ns-render camera-path \
  --load-config "${CONFIG}" \
  --camera-path-filename "${CAMERA_PATH}" \
  --output-path "${OUT_MP4}" \
  --rendered-output-names rgb

echo "Done. MP4: ${OUT_MP4}"
