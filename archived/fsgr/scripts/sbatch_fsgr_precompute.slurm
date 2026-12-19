#!/bin/bash
#SBATCH --gres=gpu:1
#SBATCH --constraint=a6000
#SBATCH -c 4
#SBATCH -t 2:00:00
#SBATCH -J fsgr_precompute
#SBATCH -o slurm_logs/%x_%j.out
#SBATCH -e slurm_logs/%x_%j.err
#SBATCH --mem=64G
#
# Precompute FSGR VGGT GuideFeatures for one Nerfstudio pack.
#
#   export NERF_PACK=/scratch/$USER/wriva/wriva_work_exports/t02_v01_s00_input_locked_v2_100
#   sbatch ${REPO_ROOT:-$HOME/nerf}/fsgr/scripts/sbatch_fsgr_precompute.slurm
#
# Output goes to ${NERF_PACK}/fsgr_cache/.

set -euo pipefail

: "${USER:=$(whoami)}"
NERF_PACK="${NERF_PACK:-/scratch/${USER}/wriva/wriva_work_exports/t02_v01_s00_input_locked_v2_100}"
CACHE_DIR="${CACHE_DIR:-${NERF_PACK}/fsgr_cache}"
VGGT_CHECKPOINT="${VGGT_CHECKPOINT:-facebook/VGGT-1B}"
VGGT_PATH="${VGGT_PATH:-/scratch/${USER}/vggt}"
IMAGE_SIZE="${IMAGE_SIZE:-518}"
PATCH_SIZE="${PATCH_SIZE:-14}"
ALL_FRAMES_FLAG="${ALL_FRAMES:+--all-frames}"
CONDA_ENV="${CONDA_ENV:-ns2}"
CONDA_BASE="${CONDA_BASE:-}"
PYTHONNOUSERSITE="${PYTHONNOUSERSITE:-1}"

if [[ -n "${SLURM_SUBMIT_DIR:-}" && -f "${SLURM_SUBMIT_DIR}/fsgr/scripts/resolve_fsgr_paths.sh" ]]; then
  # shellcheck source=/dev/null
  source "${SLURM_SUBMIT_DIR}/fsgr/scripts/resolve_fsgr_paths.sh"
elif [[ -n "${NERF_ROOT:-}" && -f "${NERF_ROOT}/fsgr/scripts/resolve_fsgr_paths.sh" ]]; then
  # shellcheck source=/dev/null
  source "${NERF_ROOT}/fsgr/scripts/resolve_fsgr_paths.sh"
else
  # shellcheck source=resolve_fsgr_paths.sh
  source "$(cd "$(dirname "${BASH_SOURCE[0]}")" 2>/dev/null && pwd)/resolve_fsgr_paths.sh"
fi
resolve_fsgr_paths

echo "=== Job ${SLURM_JOB_ID:-local} host=$(hostname) date=$(date -Is) ==="
echo "NERF_PACK=${NERF_PACK}"
echo "CACHE_DIR=${CACHE_DIR}"
echo "VGGT_CHECKPOINT=${VGGT_CHECKPOINT}  VGGT_PATH=${VGGT_PATH} REPO_ROOT=${REPO_ROOT}"

if [[ ! -f "${NERF_PACK}/transforms.json" ]]; then
  echo "Missing ${NERF_PACK}/transforms.json" >&2
  exit 1
fi

# shellcheck source=slurm_common.sh
source "${WRIVA_SCRIPTS}/slurm_common.sh"

slurm_activate_conda "${CONDA_ENV:-ns2}"
module load gcc/11.4.0 2>/dev/null || true
module load cuda/12.4.1 2>/dev/null || true

mkdir -p "${CACHE_DIR}"
echo "Running fsgr.precompute_features ..."
python -m fsgr.precompute_features \
  --pack "${NERF_PACK}" \
  --out "${CACHE_DIR}" \
  --vggt-checkpoint "${VGGT_CHECKPOINT}" \
  --vggt-path "${VGGT_PATH}" \
  --image-size "${IMAGE_SIZE}" \
  --patch-size "${PATCH_SIZE}" \
  --device cuda \
  ${ALL_FRAMES_FLAG}

echo "Cache contents (sample):"
# Avoid SIGPIPE under `set -o pipefail` when head closes early.
set +o pipefail
ls -la "${CACHE_DIR}" | head -20 || true
set -o pipefail
echo "Cache npz count: $(ls -1 "${CACHE_DIR}"/*.npz 2>/dev/null | wc -l)"
echo "=== done ==="
