#!/bin/bash
#SBATCH -A spinquest_standard
#SBATCH -p gpu
#SBATCH --gres=gpu:1
#SBATCH -c 4
#SBATCH -t 3:00:00
#SBATCH -J nerf_ds8
#SBATCH -o slurm_logs/%x_%j.out
#SBATCH -e slurm_logs/%x_%j.err
#SBATCH --mem=64G
#
# Re-train nerfacto with downscaled images for better pixel coverage.
#   NERF_PACK=... DOWNSCALE=8 sbatch this_script.slurm

set -euo pipefail

: "${USER:=$(whoami)}"
NERF_PACK="${NERF_PACK:-/scratch/${USER}/wriva/wriva_work_exports/t02_v01_s00_input}"
MAX_ITER="${MAX_ITER:-30000}"
DOWNSCALE="${DOWNSCALE:-8}"
CONDA_ENV="${CONDA_ENV:-ns2}"
CONDA_BASE="${CONDA_BASE:-}"
PYTHONNOUSERSITE="${PYTHONNOUSERSITE:-1}"

echo "=== Job ${SLURM_JOB_ID:-local} host=$(hostname) date=$(date -Is) ==="
echo "NERF_PACK=${NERF_PACK} MAX_ITER=${MAX_ITER} DOWNSCALE=${DOWNSCALE}"

if [[ ! -f "${NERF_PACK}/transforms.json" ]]; then
  echo "Missing ${NERF_PACK}/transforms.json" >&2; exit 1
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
echo "conda: ${CONDA_BASE} env=${CONDA_ENV}"

cd "${NERF_PACK}"

# Pre-create downscaled images if they don't exist
DS_DIR="${NERF_PACK}/images_${DOWNSCALE}"
if [[ ! -d "${DS_DIR}" ]]; then
  echo "Creating downscaled images in ${DS_DIR}..."
  mkdir -p "${DS_DIR}"
  python3 -c "
import os, sys
from pathlib import Path
from PIL import Image
src = Path('images')
dst = Path('images_${DOWNSCALE}')
factor = ${DOWNSCALE}
for img_path in sorted(src.iterdir()):
    if img_path.suffix.lower() not in ('.jpg', '.jpeg', '.png'):
        continue
    im = Image.open(img_path)
    new_w, new_h = im.width // factor, im.height // factor
    im_resized = im.resize((new_w, new_h), Image.LANCZOS)
    im_resized.save(dst / img_path.name, quality=95)
print(f'Downscaled {len(list(dst.iterdir()))} images to {new_w}x{new_h}')
"
fi

OUTPUT_DIR="${NERF_PACK}/outputs_ds${DOWNSCALE}"

echo "Training nerfacto (${MAX_ITER} iters, downscale=${DOWNSCALE})"
ns-train nerfacto \
  --max-num-iterations "${MAX_ITER}" \
  --pipeline.model.enable-collider False \
  --viewer.quit-on-train-completion True \
  --output-dir "${OUTPUT_DIR}" \
  --vis tensorboard \
  nerfstudio-data --data . \
  --downscale-factor "${DOWNSCALE}"

CONFIG="$(find "${OUTPUT_DIR}" -name config.yml 2>/dev/null | sort | tail -1)"
echo "Training complete. Config: ${CONFIG}"
