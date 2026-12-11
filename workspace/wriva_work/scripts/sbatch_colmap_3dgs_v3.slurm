#!/bin/bash
#SBATCH -A spinquest_standard
#SBATCH -p gpu
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH -t 8:00:00
#SBATCH -J colmap_3v3
#SBATCH -o slurm_logs/%x_%j.out
#SBATCH -e slurm_logs/%x_%j.err
#SBATCH --mem=128G
#
# COLMAP SfM -> splatfacto v3 (quality): higher-res training, longer run, scale regularization,
# tighter alpha cull. Reuses existing colmap_sfm/ unless RERUN_SFM=1.
#
#   SCENE_DIR=/scratch/$USER/wriva/vggt_bundles/75pct sbatch sbatch_colmap_3dgs_v3.slurm

set -euo pipefail

: "${USER:=$(whoami)}"
SCENE_DIR="${SCENE_DIR:-/scratch/${USER}/wriva/vggt_bundles/75pct}"
MAX_ITER="${MAX_ITER:-45000}"
DOWNSCALE="${DOWNSCALE:-2}"
CONDA_ENV="${CONDA_ENV:-ns2}"
CONDA_BASE="${CONDA_BASE:-}"
PYTHONNOUSERSITE="${PYTHONNOUSERSITE:-1}"
SCRIPT_DIR="/home/qzf7nj/nerf/wriva_work/scripts"
RERUN_SFM="${RERUN_SFM:-0}"
MAX_IMAGE_SIZE_SFM="${MAX_IMAGE_SIZE_SFM:-2048}"

echo "=== Job ${SLURM_JOB_ID:-local} host=$(hostname) date=$(date -Is) ==="
echo "SCENE_DIR=${SCENE_DIR} MAX_ITER=${MAX_ITER} DOWNSCALE=${DOWNSCALE} RERUN_SFM=${RERUN_SFM}"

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

# --- Optional: stronger COLMAP SfM (delete colmap_sfm first or set RERUN_SFM=1) ---
SFM_DIR="${SCENE_DIR}/colmap_sfm"
if [[ "${RERUN_SFM}" == "1" ]]; then
  echo "RERUN_SFM=1 — removing ${SFM_DIR} and re-running SfM..."
  rm -rf "${SFM_DIR}"
fi
if [[ ! -f "${SFM_DIR}/sparse/0/images.bin" ]]; then
  echo "Running COLMAP SfM (max_image_size=${MAX_IMAGE_SIZE_SFM})..."
  python "${SCRIPT_DIR}/run_colmap_sfm.py" \
    --images "${SCENE_DIR}/images" \
    --output "${SFM_DIR}" \
    --num-threads 4 \
    --max-image-size "${MAX_IMAGE_SIZE_SFM}"
fi
if [[ ! -f "${SFM_DIR}/sparse/0/images.bin" ]]; then
  echo "COLMAP SfM failed." >&2; exit 1
fi

COLMAP_DIR="${SCENE_DIR}/colmap_proper"
mkdir -p "${COLMAP_DIR}/sparse"
if [[ -L "${COLMAP_DIR}/sparse/0" || -d "${COLMAP_DIR}/sparse/0" ]]; then
  rm -rf "${COLMAP_DIR}/sparse/0"
fi
ln -sfn "${SFM_DIR}/sparse/0" "${COLMAP_DIR}/sparse/0"
if [[ -L "${COLMAP_DIR}/images" ]]; then rm "${COLMAP_DIR}/images"; fi
ln -sfn "${SCENE_DIR}/images" "${COLMAP_DIR}/images"

# --- Pre-build downscaled images for splatfacto (colmap dataparser expects images_${N}/) ---
DS_DIR="${SCENE_DIR}/images_${DOWNSCALE}"
if [[ ! -d "${DS_DIR}" ]]; then
  echo "Creating ${DS_DIR} for downscale=${DOWNSCALE}..."
  mkdir -p "${DS_DIR}"
  python3 -c "
from pathlib import Path
from PIL import Image
src = Path('${SCENE_DIR}/images')
dst = Path('${DS_DIR}')
factor = ${DOWNSCALE}
n = 0
for p in sorted(src.iterdir()):
    if p.suffix.lower() not in ('.jpg', '.jpeg', '.png'):
        continue
    im = Image.open(p)
    nw, nh = im.width // factor, im.height // factor
    im.resize((nw, nh), Image.LANCZOS).save(dst / p.name, quality=95)
    n += 1
print(f'Wrote {n} images to {dst} ({nw}x{nh})')
"
fi
if [[ -L "${COLMAP_DIR}/images_${DOWNSCALE}" || -d "${COLMAP_DIR}/images_${DOWNSCALE}" ]]; then
  rm -rf "${COLMAP_DIR}/images_${DOWNSCALE}"
fi
ln -sfn "${DS_DIR}" "${COLMAP_DIR}/images_${DOWNSCALE}"

OUTPUT_DIR="${SCENE_DIR}/gs_outputs_colmap_v3"

echo "Training splatfacto v3: ${MAX_ITER} iters, downscale=${DOWNSCALE}"
echo "  scale regularization, cull-alpha=0.05, cull-scale=0.35, densify-grad=0.0004"

echo y | ns-train splatfacto \
  --max-num-iterations "${MAX_ITER}" \
  --viewer.quit-on-train-completion True \
  --vis tensorboard \
  --output-dir "${OUTPUT_DIR}" \
  --pipeline.model.use-scale-regularization True \
  --pipeline.model.cull-scale-thresh 0.35 \
  --pipeline.model.cull-alpha-thresh 0.05 \
  --pipeline.model.densify-grad-thresh 0.0004 \
  colmap --data "${COLMAP_DIR}" \
  --downscale-factor "${DOWNSCALE}" \
  --colmap-path sparse/0 \
  --images-path images

CONFIG="$(find "${OUTPUT_DIR}" -name config.yml 2>/dev/null | sort | tail -1)"
if [[ -z "${CONFIG}" || ! -f "${CONFIG}" ]]; then
  echo "No config.yml found." >&2; exit 2
fi
echo "Config: ${CONFIG}"

CAMERA_PATH="${SCENE_DIR}/camera_path_colmap_3dgs_v3.json"
python "${SCRIPT_DIR}/render/build_3dgs_camera_path.py" \
  --poses-from-config "${CONFIG}" \
  -o "${CAMERA_PATH}" \
  --steps 300 --seconds 20 --mode training

OUT_MP4="${SCENE_DIR}/colmap_3dgs_v3_flythrough_${SLURM_JOB_ID:-manual}.mp4"
cd "${COLMAP_DIR}"
ns-render camera-path \
  --load-config "${CONFIG}" \
  --camera-path-filename "${CAMERA_PATH}" \
  --output-path "${OUT_MP4}" \
  --rendered-output-names rgb

echo "=== Done. MP4: ${OUT_MP4} ==="
