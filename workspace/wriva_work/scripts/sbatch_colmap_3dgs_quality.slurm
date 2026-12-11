#!/bin/bash
#SBATCH -A spinquest_standard
#SBATCH -p gpu
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH -t 12:00:00
#SBATCH -J colmap_3ds_q
#SBATCH -o slurm_logs/%x_%j.out
#SBATCH -e slurm_logs/%x_%j.err
#SBATCH --mem=128G
#
# Quality 3DGS pass: COLMAP SfM (reuse if present) -> splatfacto at DOWNSCALE=2, 45k iters
# -> flythrough from interpolated *training* cameras only (no extrapolated repath).
#
# Defaults target the 100% VGGT bundle. Override SCENE_DIR for 75pct if needed.
#
#   sbatch sbatch_colmap_3dgs_quality.slurm
#
# Optional:
#   SCENE_DIR=/scratch/$USER/wriva/vggt_bundles/75pct sbatch sbatch_colmap_3dgs_quality.slurm
#   MAX_ITER=50000 DOWNSCALE=2 OUTPUT_SUFFIX=ds2_r2 sbatch ...

set -euo pipefail

: "${USER:=$(whoami)}"
SCENE_DIR="${SCENE_DIR:-/scratch/${USER}/wriva/vggt_bundles/100pct}"
MAX_ITER="${MAX_ITER:-45000}"
DOWNSCALE="${DOWNSCALE:-2}"
# Separate from gs_outputs_colmap_v2 (ds4/30k) so runs do not overwrite each other.
OUTPUT_SUFFIX="${OUTPUT_SUFFIX:-v2_ds${DOWNSCALE}_q}"
CONDA_ENV="${CONDA_ENV:-ns2}"
CONDA_BASE="${CONDA_BASE:-}"
PYTHONNOUSERSITE="${PYTHONNOUSERSITE:-1}"
SCRIPT_DIR="/home/qzf7nj/nerf/wriva_work/scripts"

echo "=== Job ${SLURM_JOB_ID:-local} host=$(hostname) date=$(date -Is) ==="
echo "SCENE_DIR=${SCENE_DIR} MAX_ITER=${MAX_ITER} DOWNSCALE=${DOWNSCALE} OUTPUT_SUFFIX=${OUTPUT_SUFFIX}"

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
# Step 1: COLMAP SfM (reuse existing sparse reconstruction when possible)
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
# Step 2: Symlink layout for splatfacto colmap dataparser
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

# ============================================================
# Step 3: Train splatfacto (quality: higher-res + more iters + same culling as v2)
# ============================================================
OUTPUT_DIR="${SCENE_DIR}/gs_outputs_${OUTPUT_SUFFIX}"

echo "Training splatfacto -> ${OUTPUT_DIR} (${MAX_ITER} iters, downscale=${DOWNSCALE})"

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
# Step 4: Camera path = interpolation over training cameras only
# ============================================================
CONFIG="$(find "${OUTPUT_DIR}" -name config.yml 2>/dev/null | sort | tail -1)"
if [[ -z "${CONFIG}" || ! -f "${CONFIG}" ]]; then
  echo "No config.yml found under ${OUTPUT_DIR} — training may have failed." >&2; exit 2
fi
echo "Config: ${CONFIG}"

CAMERA_PATH="${SCENE_DIR}/camera_path_colmap_3dgs_training_${SLURM_JOB_ID:-manual}.json"

echo "Building camera path from training views (interpolated, no extrapolation)..."
python "${SCRIPT_DIR}/render/build_3dgs_camera_path.py" \
  --poses-from-config "${CONFIG}" \
  -o "${CAMERA_PATH}" \
  --steps 300 --seconds 15 --mode training

# ============================================================
# Step 5: Render flythrough MP4
# ============================================================
OUT_MP4="${SCENE_DIR}/colmap_3dgs_quality_flythrough_${SLURM_JOB_ID:-manual}.mp4"
echo "Rendering flythrough to ${OUT_MP4} ..."
ns-render camera-path \
  --load-config "${CONFIG}" \
  --camera-path-filename "${CAMERA_PATH}" \
  --output-path "${OUT_MP4}" \
  --rendered-output-names rgb

echo "=== Done ==="
echo "MP4:  ${OUT_MP4}"
echo "CONFIG: ${CONFIG}"
echo "CAMERA_PATH: ${CAMERA_PATH}"
