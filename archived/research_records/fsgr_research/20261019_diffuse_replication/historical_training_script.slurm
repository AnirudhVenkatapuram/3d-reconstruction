#!/bin/bash
#SBATCH --gres=gpu:1
#SBATCH --constraint=a6000
#SBATCH -c 4
#SBATCH -t 8:00:00
#SBATCH -J nested_retrain
#SBATCH -o slurm_logs/%x_%A_%a.out
#SBATCH -e slurm_logs/%x_%A_%a.err
#SBATCH --mem=128G
#SBATCH --array=0-5
#
# Retrain nerfacto + splatfacto on nested capture-budget packs (100 / 90 / 75).
# Same locked val/test; train pool shrinks. Array:
#   0 nerfacto 100%  1 nerfacto 90%  2 nerfacto 75%
#   3 splatfacto 100% 4 splatfacto 90% 5 splatfacto 75%
#
set -euo pipefail

: "${USER:=$(whoami)}"
EXPORTS="${EXPORTS:-/scratch/${USER}/wriva/wriva_work_exports}"
PACK100="${PACK100:-${EXPORTS}/t02_v01_s00_input_nested_100}"
PACK90="${PACK90:-${EXPORTS}/t02_v01_s00_input_nested_90}"
PACK75="${PACK75:-${EXPORTS}/t02_v01_s00_input_nested_75}"
MAX_ITER="${MAX_ITER:-30000}"
DOWNSCALE="${DOWNSCALE:-4}"
NERF_TAG="${NERF_TAG:-outputs_ds${DOWNSCALE}_nested_i30k}"
SPLAT_TAG="${SPLAT_TAG:-gs_nested}"
CONDA_ENV="${CONDA_ENV:-ns2}"
CONDA_BASE="${CONDA_BASE:-}"
PYTHONNOUSERSITE="${PYTHONNOUSERSITE:-1}"

if [[ -n "${SCRIPT_DIR:-}" ]]; then
  :
elif [[ -n "${SLURM_SUBMIT_DIR:-}" && -d "${SLURM_SUBMIT_DIR}/wriva_work/scripts" ]]; then
  SCRIPT_DIR="${SLURM_SUBMIT_DIR}/wriva_work/scripts"
elif [[ -n "${NERF_ROOT:-}" ]]; then
  SCRIPT_DIR="${NERF_ROOT}/wriva_work/scripts"
else
  SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" 2>/dev/null && pwd)" || SCRIPT_DIR=""
fi
if [[ -z "${SCRIPT_DIR}" || ! -f "${SCRIPT_DIR}/resolve_conda_base.sh" ]]; then
  echo "Set SCRIPT_DIR or NERF_ROOT (or sbatch from repo root)." >&2
  exit 1
fi

echo "=== Job ${SLURM_JOB_ID:-local} array_task=${SLURM_ARRAY_TASK_ID:-?} host=$(hostname) date=$(date -Is) ==="

# shellcheck source=/dev/null
source "${SCRIPT_DIR}/resolve_conda_base.sh"
source "${CONDA_BASE}/etc/profile.d/conda.sh"
conda_activate_robust "${CONDA_ENV}"
export PYTHONNOUSERSITE
python -c "import torch; print('env ok, torch', torch.__version__)"
module load gcc/11.4.0 2>/dev/null || true
module load cuda/12.4.1 2>/dev/null || true

ensure_downscale() {
  local NERF_PACK="$1"
  cd "${NERF_PACK}"
  local DS_DIR="${NERF_PACK}/images_${DOWNSCALE}"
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
}

train_nerfacto() {
  local NERF_PACK="$1"
  ensure_downscale "${NERF_PACK}"
  local OUTPUT_DIR="${NERF_PACK}/${NERF_TAG}"
  echo "Training nerfacto -> ${OUTPUT_DIR}"
  cd "${NERF_PACK}"
  ns-train nerfacto \
    --max-num-iterations "${MAX_ITER}" \
    --pipeline.model.enable-collider False \
    --viewer.quit-on-train-completion True \
    --output-dir "${OUTPUT_DIR}" \
    --vis tensorboard \
    nerfstudio-data --data . \
    --downscale-factor "${DOWNSCALE}"
  echo "Done nerfacto. Config: $(find "${OUTPUT_DIR}" -name config.yml 2>/dev/null | sort | tail -1)"
}

train_splatfacto() {
  local NERF_PACK="$1"
  ensure_downscale "${NERF_PACK}"
  local OUTPUT_DIR="${NERF_PACK}/${SPLAT_TAG}"
  echo "Training splatfacto -> ${OUTPUT_DIR}"
  cd "${NERF_PACK}"
  echo y | ns-train splatfacto \
    --max-num-iterations "${MAX_ITER}" \
    --viewer.quit-on-train-completion True \
    --output-dir "${OUTPUT_DIR}" \
    --vis tensorboard \
    --pipeline.model.cull-scale-thresh 0.5 \
    --pipeline.model.cull-alpha-thresh 0.005 \
    --pipeline.model.densify-grad-thresh 0.0004 \
    nerfstudio-data --data . \
    --downscale-factor "${DOWNSCALE}"
  echo "Done splatfacto. Config: $(find "${OUTPUT_DIR}" -name config.yml 2>/dev/null | sort | tail -1)"
}

case "${SLURM_ARRAY_TASK_ID}" in
  0) train_nerfacto "${PACK100}" ;;
  1) train_nerfacto "${PACK90}" ;;
  2) train_nerfacto "${PACK75}" ;;
  3) train_splatfacto "${PACK100}" ;;
  4) train_splatfacto "${PACK90}" ;;
  5) train_splatfacto "${PACK75}" ;;
  *)
    echo "Bad SLURM_ARRAY_TASK_ID=${SLURM_ARRAY_TASK_ID}" >&2
    exit 1
    ;;
esac
