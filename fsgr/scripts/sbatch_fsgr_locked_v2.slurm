#!/bin/bash
#SBATCH --gres=gpu:1
#SBATCH --constraint=a6000
#SBATCH -c 4
#SBATCH -t 8:00:00
#SBATCH -J fsgr_locked_v2
#SBATCH -o slurm_logs/%x_%j.out
#SBATCH -e slurm_logs/%x_%j.err
#SBATCH --mem=128G
#
# Train FSGR (ns-train fsgr) on a locked-v2 pack, mirroring sbatch_splatfacto_locked_v2.slurm.
# Reads the precomputed VGGT cache from ${NERF_PACK}/fsgr_cache.
#
#   export NERF_PACK=/scratch/$USER/wriva/wriva_work_exports/t02_v01_s00_input_locked_v2_100
#   sbatch ${REPO_ROOT:-$HOME/nerf}/fsgr/scripts/sbatch_fsgr_locked_v2.slurm

set -euo pipefail

: "${USER:=$(whoami)}"
NERF_PACK="${NERF_PACK:-/scratch/${USER}/wriva/wriva_work_exports/t02_v01_s00_input_locked_v2_100}"
CACHE_DIR="${CACHE_DIR:-${NERF_PACK}/fsgr_cache}"
MAX_ITER="${MAX_ITER:-30000}"
DOWNSCALE="${DOWNSCALE:-4}"
OUTPUT_TAG="${OUTPUT_TAG:-fsgr_locked_v2}"
CONDA_ENV="${CONDA_ENV:-ns2}"
CONDA_BASE="${CONDA_BASE:-}"
PYTHONNOUSERSITE="${PYTHONNOUSERSITE:-1}"
ALPHA="${ALPHA:-1.0}"
BETA="${BETA:-0.1}"
DENS_LAMBDA="${DENS_LAMBDA:-2.0}"
SAL_L1_LAMBDA="${SAL_L1_LAMBDA:-1.0}"
ENABLE_PERCEPTUAL="${ENABLE_PERCEPTUAL:-True}"
SALIENCY_WEIGHTED_L1="${SALIENCY_WEIGHTED_L1:-True}"
VGGT_CHECKPOINT="${VGGT_CHECKPOINT:-facebook/VGGT-1B}"
VGGT_PATH="${VGGT_PATH:-/scratch/${USER}/vggt}"

# shellcheck source=resolve_fsgr_paths.sh
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" 2>/dev/null && pwd)/resolve_fsgr_paths.sh" 2>/dev/null || true
if [[ -n "${SLURM_SUBMIT_DIR:-}" && -f "${SLURM_SUBMIT_DIR}/fsgr/scripts/resolve_fsgr_paths.sh" ]]; then
  # shellcheck source=/dev/null
  source "${SLURM_SUBMIT_DIR}/fsgr/scripts/resolve_fsgr_paths.sh"
elif [[ -n "${NERF_ROOT:-}" && -f "${NERF_ROOT}/fsgr/scripts/resolve_fsgr_paths.sh" ]]; then
  # shellcheck source=/dev/null
  source "${NERF_ROOT}/fsgr/scripts/resolve_fsgr_paths.sh"
fi
resolve_fsgr_paths

echo "=== Job ${SLURM_JOB_ID:-local} host=$(hostname) date=$(date -Is) ==="
echo "NERF_PACK=${NERF_PACK} MAX_ITER=${MAX_ITER} DOWNSCALE=${DOWNSCALE} OUTPUT_TAG=${OUTPUT_TAG}"
echo "CACHE_DIR=${CACHE_DIR} REPO_ROOT=${REPO_ROOT}"
echo "beta=${BETA} dens=${DENS_LAMBDA} sal_l1=${SAL_L1_LAMBDA} weighted=${SALIENCY_WEIGHTED_L1} percept=${ENABLE_PERCEPTUAL}"

if [[ ! -f "${NERF_PACK}/transforms.json" ]]; then
  echo "Missing ${NERF_PACK}/transforms.json" >&2
  exit 1
fi
if [[ ! -d "${CACHE_DIR}" ]]; then
  echo "Missing FSGR cache ${CACHE_DIR}; run sbatch_fsgr_precompute.slurm first." >&2
  exit 1
fi

# shellcheck source=slurm_common.sh
source "${WRIVA_SCRIPTS}/slurm_common.sh"
slurm_activate_conda "${CONDA_ENV:-ns2}"
module load gcc/11.4.0 2>/dev/null || true
module load cuda/12.4.1 2>/dev/null || true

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

OUTPUT_DIR="${NERF_PACK}/${OUTPUT_TAG}"
mkdir -p "${OUTPUT_DIR}"

echo "Training FSGR -> ${OUTPUT_DIR}"
echo y | ns-train fsgr \
  --max-num-iterations "${MAX_ITER}" \
  --viewer.quit-on-train-completion True \
  --output-dir "${OUTPUT_DIR}" \
  --vis tensorboard \
  --pipeline.model.cull-scale-thresh 0.5 \
  --pipeline.model.cull-alpha-thresh 0.005 \
  --pipeline.model.densify-grad-thresh 0.0004 \
  --pipeline.model.alpha "${ALPHA}" \
  --pipeline.model.beta "${BETA}" \
  --pipeline.model.densify-saliency-lambda "${DENS_LAMBDA}" \
  --pipeline.model.saliency-l1-lambda "${SAL_L1_LAMBDA}" \
  --pipeline.model.saliency-weighted-l1 "${SALIENCY_WEIGHTED_L1}" \
  --pipeline.model.enable-perceptual-loss "${ENABLE_PERCEPTUAL}" \
  --pipeline.model.feature-cache-dir "${CACHE_DIR}" \
  --pipeline.model.vggt-checkpoint "${VGGT_CHECKPOINT}" \
  --pipeline.model.vggt-path "${VGGT_PATH}" \
  nerfstudio-data --data . \
  --downscale-factor "${DOWNSCALE}"

CONFIG="$(find "${OUTPUT_DIR}" -name config.yml 2>/dev/null | sort | tail -1)"
echo "Done. Config: ${CONFIG}"
