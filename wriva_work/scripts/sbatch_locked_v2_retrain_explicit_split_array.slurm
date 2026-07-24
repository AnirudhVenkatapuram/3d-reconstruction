#!/bin/bash
#SBATCH --gres=gpu:1
#SBATCH --constraint=a6000
#SBATCH -c 4
#SBATCH -t 8:00:00
#SBATCH -J lv2_exsplit
#SBATCH -o slurm_logs/%x_%A_%a.out
#SBATCH -e slurm_logs/%x_%A_%a.err
#SBATCH --mem=128G
#SBATCH --array=0-3
#
# Retrain nerfacto + splatfacto on locked v2 packs after transforms.json includes
# train_filenames / val_filenames / test_filenames (Nerfstudio explicit splits).
#
# Run patch on scratch packs first (once per pack), then submit this array:
#   export PACK100=/scratch/$USER/wriva/wriva_work_exports/t02_v01_s00_input_locked_v2_100
#   export PACK75=/scratch/$USER/wriva/wriva_work_exports/t02_v01_s00_input_locked_v2_75
#   python wriva_work/scripts/patch_locked_pack_split_filenames.py "$PACK100"
#   python .../patch_locked_pack_split_filenames.py "$PACK75"
#   sbatch wriva_work/scripts/sbatch_locked_v2_retrain_explicit_split_array.slurm
#
# Array tasks:
#   0 = nerfacto 100%   1 = nerfacto 75%
#   2 = splatfacto 100% 3 = splatfacto 75%
#
set -euo pipefail

: "${USER:=$(whoami)}"
PACK100="${PACK100:-/scratch/${USER}/wriva/wriva_work_exports/t02_v01_s00_input_locked_v2_100}"
PACK75="${PACK75:-/scratch/${USER}/wriva/wriva_work_exports/t02_v01_s00_input_locked_v2_75}"
MAX_ITER="${MAX_ITER:-30000}"
DOWNSCALE="${DOWNSCALE:-4}"
# New output trees (do not overwrite prior locked_v2_i30k / gs_locked_v2)
NERF_TAG="${NERF_TAG:-outputs_ds${DOWNSCALE}_locked_v2_explicit_split_i30k}"
SPLAT_TAG="${SPLAT_TAG:-gs_locked_v2_explicit_split}"
CONDA_ENV="${CONDA_ENV:-ns2}"
CONDA_BASE="${CONDA_BASE:-}"
PYTHONNOUSERSITE="${PYTHONNOUSERSITE:-1}"
# Slurm copies this script to spool; resolve from submit cwd (repo root) or override.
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
  echo "Set SCRIPT_DIR or NERF_ROOT (or sbatch from repo root) so wriva_work/scripts is found." >&2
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

patch_pack() {
  local P="$1"
  if [[ ! -d "$P" ]]; then
    echo "Missing pack: $P" >&2
    exit 1
  fi
  # Skip patch when merged transforms.json already carries explicit split lists
  # (transforms_train/val/test.json may have been cleaned up).
  if python - "$P" <<'PY'
import json, sys
from pathlib import Path
d = json.loads((Path(sys.argv[1]) / "transforms.json").read_text())
ok = all(k in d for k in ("train_filenames", "val_filenames", "test_filenames"))
sys.exit(0 if ok else 1)
PY
  then
    echo "transforms.json already has explicit split filenames; skipping patch."
    return 0
  fi
  python "${SCRIPT_DIR}/patch_locked_pack_split_filenames.py" "${P}"
}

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

case "${SLURM_ARRAY_TASK_ID}" in
  0)
    patch_pack "${PACK100}"
    NERF_PACK="${PACK100}"
    ensure_downscale "${NERF_PACK}"
    OUTPUT_DIR="${NERF_PACK}/${NERF_TAG}"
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
    ;;
  1)
    patch_pack "${PACK75}"
    NERF_PACK="${PACK75}"
    ensure_downscale "${NERF_PACK}"
    OUTPUT_DIR="${NERF_PACK}/${NERF_TAG}"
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
    ;;
  2)
    patch_pack "${PACK100}"
    NERF_PACK="${PACK100}"
    ensure_downscale "${NERF_PACK}"
    OUTPUT_DIR="${NERF_PACK}/${SPLAT_TAG}"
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
    ;;
  3)
    patch_pack "${PACK75}"
    NERF_PACK="${PACK75}"
    ensure_downscale "${NERF_PACK}"
    OUTPUT_DIR="${NERF_PACK}/${SPLAT_TAG}"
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
    ;;
  *)
    echo "Bad SLURM_ARRAY_TASK_ID=${SLURM_ARRAY_TASK_ID}" >&2
    exit 1
    ;;
esac

CONFIG="$(find "${OUTPUT_DIR}" -name config.yml 2>/dev/null | sort | tail -1)"
echo "Done. Config: ${CONFIG}"
