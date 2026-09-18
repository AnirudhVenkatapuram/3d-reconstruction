#!/bin/bash
#SBATCH --gres=gpu:1
#SBATCH --constraint=a6000
#SBATCH -c 4
#SBATCH -t 6:00:00
#SBATCH -J vggt_locked
#SBATCH -o slurm_logs/%x_%A_%a.out
#SBATCH -e slurm_logs/%x_%A_%a.err
#SBATCH --mem=128G
#SBATCH --array=0-2
#
# Locked-pack VGGT pipeline (paper rows 5–6):
#   0 = prepare bundle + VGGT inference
#   1 = export poses + train nerfacto
#   2 = train splatfacto (reuse poses from task 0)
#
#   PACK=.../t02_v01_s00_input_locked_v2_100 LABEL=100pct \
#   sbatch sbatch_vggt_locked_v2.slurm
#
set -euo pipefail

: "${USER:=$(whoami)}"
PACK="${PACK:-/scratch/${USER}/wriva/wriva_work_exports/t02_v01_s00_input_locked_v2_100}"
LABEL="${LABEL:-100pct}"
MAX_ITER="${MAX_ITER:-30000}"
DOWNSCALE="${DOWNSCALE:-4}"
VGGT_REPO="${VGGT_REPO:-/scratch/${USER}/vggt}"
CONDA_ENV="${CONDA_ENV:-ns2}"
VGGT_ENV="${VGGT_ENV:-vggt}"
CONDA_BASE="${CONDA_BASE:-}"
PYTHONNOUSERSITE="${PYTHONNOUSERSITE:-1}"
# Prefer SLURM_SUBMIT_DIR over a possibly-stale exported SCRIPT_DIR.
if [[ -n "${SLURM_SUBMIT_DIR:-}" && -d "${SLURM_SUBMIT_DIR}/wriva_work/scripts" ]]; then
  SCRIPT_DIR="${SLURM_SUBMIT_DIR}/wriva_work/scripts"
elif [[ -n "${NERF_ROOT:-}" && -d "${NERF_ROOT}/wriva_work/scripts" ]]; then
  SCRIPT_DIR="${NERF_ROOT}/wriva_work/scripts"
elif [[ -n "${SCRIPT_DIR:-}" && -f "${SCRIPT_DIR}/slurm_common.sh" ]]; then
  :
else
  SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" 2>/dev/null && pwd)" || SCRIPT_DIR=""
fi
if [[ -z "${SCRIPT_DIR}" || ! -f "${SCRIPT_DIR}/resolve_conda_base.sh" ]]; then
  echo "Set SCRIPT_DIR or NERF_ROOT (or sbatch from repo root) so wriva_work/scripts is found." >&2
  exit 1
fi
# shellcheck source=slurm_common.sh
source "${SCRIPT_DIR}/slurm_common.sh"

BUNDLE="${PACK}/vggt_bundle"
SPARSE="${BUNDLE}/sparse"
POSE_EXPORT="${PACK}/pose_exports/vggt_${LABEL}"
NERF_OUT="${PACK}/outputs_vggt_locked_${LABEL}_nerf_i30k"
SPLAT_OUT="${PACK}/gs_vggt_locked_${LABEL}"

TASK="${SLURM_ARRAY_TASK_ID:-0}"
echo "=== Job ${SLURM_JOB_ID:-local} task=${TASK} host=$(hostname) date=$(date -Is) ==="

_activate_ns2() {
  slurm_activate_conda "${CONDA_ENV:-ns2}"
  module load gcc/11.4.0 2>/dev/null || true
  module load cuda/12.4.1 2>/dev/null || true
}

_activate_vggt() {
  slurm_activate_vggt_env "${VGGT_ENV:-vggt}"
  export PYTHONPATH="${VGGT_REPO}:${PYTHONPATH:-}"
  module load gcc/11.4.0 2>/dev/null || true
  module load cuda/12.4.1 2>/dev/null || true
}

if [[ "${TASK}" == "0" ]]; then
  _activate_ns2
  python "${SCRIPT_DIR}/prepare_vggt_locked_pack.py" "${PACK}" -o "${BUNDLE}"

  _activate_vggt

  mkdir -p "${SPARSE}"
  cd "${VGGT_REPO}"
  python demo_colmap.py --scene_dir "${BUNDLE}" ${VGGT_EXTRA_ARGS:-}

  _activate_ns2
  python "${SCRIPT_DIR}/vggt_sparse_to_transforms.py" \
    --pack "${PACK}" \
    --sparse "${SPARSE}" \
    --output "${POSE_EXPORT}"
  echo "VGGT poses exported to ${POSE_EXPORT}"
  exit 0
fi

if [[ ! -f "${POSE_EXPORT}/transforms.json" ]]; then
  echo "Missing ${POSE_EXPORT}/transforms.json — run array task 0 first." >&2
  exit 1
fi

_activate_ns2
cd "${POSE_EXPORT}"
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

if [[ "${TASK}" == "1" ]]; then
  echo y | ns-train nerfacto \
    --max-num-iterations "${MAX_ITER}" \
    --viewer.quit-on-train-completion True \
    --vis tensorboard \
    --output-dir "${NERF_OUT}" \
    nerfstudio-data --data "${POSE_EXPORT}" \
    --downscale-factor "${DOWNSCALE}"
elif [[ "${TASK}" == "2" ]]; then
  echo y | ns-train splatfacto \
    --max-num-iterations "${MAX_ITER}" \
    --viewer.quit-on-train-completion True \
    --vis tensorboard \
    --output-dir "${SPLAT_OUT}" \
    nerfstudio-data --data "${POSE_EXPORT}" \
    --downscale-factor "${DOWNSCALE}"
fi

echo "=== done task=${TASK} ==="
