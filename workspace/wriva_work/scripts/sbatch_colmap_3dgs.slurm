#!/bin/bash
#SBATCH -A spinquest_standard
#SBATCH -p gpu
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH -t 6:00:00
#SBATCH -J colmap_3dgs
#SBATCH -o slurm_logs/%x_%j.out
#SBATCH -e slurm_logs/%x_%j.err
#SBATCH --mem=128G
#
# Full pipeline: COLMAP SfM (pycolmap) -> splatfacto training -> flythrough render.
# Uses proper COLMAP poses instead of VGGT feedforward poses.
#
#   SCENE_DIR=/scratch/$USER/wriva/vggt_bundles/100pct sbatch sbatch_colmap_3dgs.slurm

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

# ============================================================
# Step 1: COLMAP SfM via pycolmap (CPU, ~30-60 min)
# ============================================================
SFM_DIR="${SCENE_DIR}/colmap_sfm"
if [[ -f "${SFM_DIR}/sparse/0/images.bin" ]]; then
  echo "COLMAP SfM output already exists at ${SFM_DIR}/sparse/0 — skipping."
else
  echo "Running COLMAP SfM on ${SCENE_DIR}/images ..."
  python "${SCRIPT_DIR}/run_colmap_sfm.py" \
    --images "${SCENE_DIR}/images" \
    --output "${SFM_DIR}" \
    --num-threads 4 \
    --max-image-size 1600
fi

if [[ ! -f "${SFM_DIR}/sparse/0/images.bin" ]]; then
  echo "COLMAP SfM failed — no sparse/0/images.bin found." >&2; exit 1
fi

# ============================================================
# Step 2: Symlink layout for splatfacto's colmap dataparser
# ============================================================
COLMAP_DIR="${SCENE_DIR}/colmap_proper"
mkdir -p "${COLMAP_DIR}/sparse"
if [[ -L "${COLMAP_DIR}/sparse/0" || -d "${COLMAP_DIR}/sparse/0" ]]; then
  rm -rf "${COLMAP_DIR}/sparse/0"
fi
ln -sfn "${SFM_DIR}/sparse/0" "${COLMAP_DIR}/sparse/0"
if [[ -L "${COLMAP_DIR}/images" ]]; then rm "${COLMAP_DIR}/images"; fi
ln -sfn "${SCENE_DIR}/images" "${COLMAP_DIR}/images"

echo "Symlink layout ready at ${COLMAP_DIR}"
echo "  sparse/0 -> ${SFM_DIR}/sparse/0"
echo "  images   -> ${SCENE_DIR}/images"

# ============================================================
# Step 3: Train splatfacto (30K iters)
# ============================================================
OUTPUT_DIR="${SCENE_DIR}/gs_outputs_colmap_v2"

echo "Training splatfacto on COLMAP poses (${MAX_ITER} iters, downscale=${DOWNSCALE})"
echo "  No random init (COLMAP points only), aggressive culling, no camera optimizer"

echo y | ns-train splatfacto \
  --max-num-iterations "${MAX_ITER}" \
  --viewer.quit-on-train-completion True \
  --vis tensorboard \
  --output-dir "${OUTPUT_DIR}" \
  --pipeline.model.cull-scale-thresh 0.5 \
  --pipeline.model.cull-alpha-thresh 0.005 \
  --pipeline.model.densify-grad-thresh 0.0004 \
  colmap --data "${COLMAP_DIR}" \
  --downscale-factor "${DOWNSCALE}" \
  --colmap-path sparse/0 \
  --images-path images

# ============================================================
# Step 4: Build camera path from COLMAP training views
# ============================================================
CONFIG="$(find "${OUTPUT_DIR}" -name config.yml 2>/dev/null | sort | tail -1)"
if [[ -z "${CONFIG}" || ! -f "${CONFIG}" ]]; then
  echo "No config.yml found — training may have failed." >&2; exit 2
fi
echo "Config: ${CONFIG}"

CAMERA_PATH="${SCENE_DIR}/camera_path_colmap_3dgs.json"

echo "Building camera path from dataparser train cameras (matches training exactly)..."
python "${SCRIPT_DIR}/render/build_3dgs_camera_path.py" \
  --poses-from-config "${CONFIG}" \
  -o "${CAMERA_PATH}" \
  --steps 300 --seconds 15 --mode training

# ============================================================
# Step 5: Render flythrough MP4
# ============================================================
OUT_MP4="${SCENE_DIR}/colmap_3dgs_flythrough_${SLURM_JOB_ID:-manual}.mp4"
echo "Rendering flythrough to ${OUT_MP4} ..."
ns-render camera-path \
  --load-config "${CONFIG}" \
  --camera-path-filename "${CAMERA_PATH}" \
  --output-path "${OUT_MP4}" \
  --rendered-output-names rgb

echo "=== Done. MP4: ${OUT_MP4} ==="
