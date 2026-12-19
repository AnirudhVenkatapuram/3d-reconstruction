#!/bin/bash
#SBATCH --gres=gpu:1
#SBATCH -c 4
#SBATCH -t 8:00:00
#SBATCH -J colmap_locked_train
#SBATCH -o slurm_logs/%x_%A_%a.out
#SBATCH -e slurm_logs/%x_%A_%a.err
#SBATCH --mem=128G
#SBATCH --array=0-1
#
# Train nerfacto + splatfacto on COLMAP-exported poses (paper rows 3–4).
# Requires pose_exports/colmap_<LABEL>/transforms.json from sbatch_colmap_locked_v2_sfm.slurm.
#
# Array: 0 = nerfacto (row 3), 1 = splatfacto (row 4)
#
#   PACK=.../t02_v01_s00_input_locked_v2_100 LABEL=100pct \
#   sbatch sbatch_colmap_locked_v2_train.slurm
#
set -euo pipefail

: "${USER:=$(whoami)}"
PACK="${PACK:-/scratch/${USER}/wriva/wriva_work_exports/t02_v01_s00_input_locked_v2_100}"
LABEL="${LABEL:-100pct}"
MAX_ITER="${MAX_ITER:-30000}"
DOWNSCALE="${DOWNSCALE:-4}"
CONDA_ENV="${CONDA_ENV:-ns2}"
CONDA_BASE="${CONDA_BASE:-}"
PYTHONNOUSERSITE="${PYTHONNOUSERSITE:-1}"
if [[ -n "${SLURM_SUBMIT_DIR:-}" && -d "${SLURM_SUBMIT_DIR}/wriva_work/scripts" ]]; then
  SCRIPT_DIR="${SLURM_SUBMIT_DIR}/wriva_work/scripts"
elif [[ -n "${NERF_ROOT:-}" && -d "${NERF_ROOT}/wriva_work/scripts" ]]; then
  SCRIPT_DIR="${NERF_ROOT}/wriva_work/scripts"
else
  SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" 2>/dev/null && pwd)" || SCRIPT_DIR=""
fi
if [[ -z "${SCRIPT_DIR}" || ! -f "${SCRIPT_DIR}/slurm_common.sh" ]]; then
  echo "Set NERF_ROOT or sbatch from repo root so wriva_work/scripts is found." >&2
  exit 1
fi
# shellcheck source=slurm_common.sh
source "${SCRIPT_DIR}/slurm_common.sh"

POSE_DATA="${PACK}/pose_exports/colmap_${LABEL}"
NERF_OUT="${PACK}/outputs_colmap_locked_${LABEL}_nerf_i30k"
SPLAT_OUT="${PACK}/gs_colmap_locked_${LABEL}"

TASK="${SLURM_ARRAY_TASK_ID:-0}"
echo "=== Job ${SLURM_JOB_ID:-local} task=${TASK} host=$(hostname) date=$(date -Is) ==="
echo "POSE_DATA=${POSE_DATA}"

if [[ ! -f "${POSE_DATA}/transforms.json" ]]; then
  echo "Missing ${POSE_DATA}/transforms.json — run sbatch_colmap_locked_v2_sfm.slurm first." >&2
  exit 1
fi

slurm_activate_conda "${CONDA_ENV:-ns2}"
module load gcc/11.4.0 2>/dev/null || true
module load cuda/12.4.1 2>/dev/null || true

# Ensure downscaled images exist (incremental — fills any missing files)
cd "${POSE_DATA}"
mkdir -p "images_${DOWNSCALE}"
python3 -c "
from pathlib import Path
from PIL import Image
src = Path('images')
dst = Path('images_${DOWNSCALE}')
added = 0
for p in sorted(src.glob('*')):
    if p.suffix.lower() not in ('.jpg','.jpeg','.png'): continue
    out = dst / p.name
    if out.exists(): continue
    im = Image.open(p)
    w, h = im.size
    nw, nh = max(1, w // ${DOWNSCALE}), max(1, h // ${DOWNSCALE})
    im.resize((nw, nh), Image.Resampling.LANCZOS).save(out, quality=95)
    added += 1
print(f'images_${DOWNSCALE}: {len(list(dst.glob(\"*\")))} files ({added} newly downscaled)')
"

if [[ "${TASK}" == "0" ]]; then
  echo "Training nerfacto (COLMAP poses) ..."
  echo y | ns-train nerfacto \
    --max-num-iterations "${MAX_ITER}" \
    --viewer.quit-on-train-completion True \
    --vis tensorboard \
    --output-dir "${NERF_OUT}" \
    nerfstudio-data --data "${POSE_DATA}" \
    --downscale-factor "${DOWNSCALE}"
else
  echo "Training splatfacto (COLMAP poses) ..."
  echo y | ns-train splatfacto \
    --max-num-iterations "${MAX_ITER}" \
    --viewer.quit-on-train-completion True \
    --vis tensorboard \
    --output-dir "${SPLAT_OUT}" \
    nerfstudio-data --data "${POSE_DATA}" \
    --downscale-factor "${DOWNSCALE}"
fi

echo "=== done task=${TASK} ==="
