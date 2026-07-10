#!/bin/bash
# Submit from the nerf repo root so slurm_logs/ is shared, e.g.:
#   cd /path/to/nerf && mkdir -p slurm_logs && sbatch wriva_work/scripts/sbatch_nerf_train_locked_v2.slurm
#SBATCH -A spinquest_standard
#SBATCH -p gpu
#SBATCH --gres=gpu:1
#SBATCH -c 4
#SBATCH -t 8:00:00
#SBATCH -J nerf_locked_v2
#SBATCH -o slurm_logs/%x_%j.out
#SBATCH -e slurm_logs/%x_%j.err
#SBATCH --mem=64G
#
# Nerfacto on protocol-v2 locked packs (transforms_train/val/test.json).
#
#   export NERF_PACK=/scratch/$USER/wriva/wriva_work_exports/t02_v01_s00_input_locked_v2_100
#   sbatch ${REPO_ROOT:-$HOME/nerf}/wriva_work/scripts/sbatch_nerf_train_locked_v2.slurm
#
#   export NERF_PACK=.../t02_v01_s00_input_locked_v2_75
#   sbatch .../sbatch_nerf_train_locked_v2.slurm
#
set -euo pipefail

: "${USER:=$(whoami)}"
NERF_PACK="${NERF_PACK:-/scratch/${USER}/wriva/wriva_work_exports/t02_v01_s00_input_locked_v2_100}"
MAX_ITER="${MAX_ITER:-30000}"
DOWNSCALE="${DOWNSCALE:-4}"
OUTPUT_TAG="${OUTPUT_TAG:-locked_v2_i30k}"
CONDA_ENV="${CONDA_ENV:-ns2}"
CONDA_BASE="${CONDA_BASE:-}"
PYTHONNOUSERSITE="${PYTHONNOUSERSITE:-1}"

echo "=== Job ${SLURM_JOB_ID:-local} host=$(hostname) date=$(date -Is) ==="
echo "NERF_PACK=${NERF_PACK} MAX_ITER=${MAX_ITER} DOWNSCALE=${DOWNSCALE} OUTPUT_TAG=${OUTPUT_TAG}"

if [[ ! -f "${NERF_PACK}/transforms_train.json" && ! -f "${NERF_PACK}/transforms.json" ]]; then
  echo "Need ${NERF_PACK}/transforms_train.json (locked v2) or transforms.json" >&2
  exit 1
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

DS_DIR="${NERF_PACK}/images_${DOWNSCALE}"
if [[ ! -d "${DS_DIR}" ]]; then
  echo "Creating downscaled images in ${DS_DIR}..."
  mkdir -p "${DS_DIR}"
  python3 -c "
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
    im.resize((new_w, new_h), Image.LANCZOS).save(dst / img_path.name, quality=95)
print('Downscaled to', new_w, 'x', new_h)
"
fi

OUTPUT_DIR="${NERF_PACK}/outputs_ds${DOWNSCALE}_${OUTPUT_TAG}"

# Optional extra ns-train args (export EXTRA_NSF_ARGS="...") if you need dataparser overrides
# so eval matches transforms_test.json — see wriva_work/METRICS_LOCKED_V2.md
echo "Training nerfacto -> ${OUTPUT_DIR}"
ns-train nerfacto \
  --max-num-iterations "${MAX_ITER}" \
  --pipeline.model.enable-collider False \
  --viewer.quit-on-train-completion True \
  --output-dir "${OUTPUT_DIR}" \
  --vis tensorboard \
  nerfstudio-data --data . \
  --downscale-factor "${DOWNSCALE}" \
  ${EXTRA_NSF_ARGS:-}

CONFIG="$(find "${OUTPUT_DIR}" -name config.yml 2>/dev/null | sort | tail -1)"
echo "Training complete. Config: ${CONFIG}"
