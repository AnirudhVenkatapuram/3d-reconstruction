#!/bin/bash
#SBATCH -c 8
#SBATCH -t 4:00:00
#SBATCH -J colmap_locked
#SBATCH -o slurm_logs/%x_%j.out
#SBATCH -e slurm_logs/%x_%j.err
#SBATCH --mem=64G
#
# Train-only COLMAP SfM + val/test registration on a locked WRIVA pack.
# Exports nerfstudio-data layout under <PACK>/pose_exports/colmap_<LABEL>/.
#
#   PACK=/scratch/$USER/wriva/wriva_work_exports/t02_v01_s00_input_locked_v2_100 \
#   LABEL=100pct sbatch sbatch_colmap_locked_v2_sfm.slurm
#
set -euo pipefail

: "${USER:=$(whoami)}"
PACK="${PACK:-/scratch/${USER}/wriva/wriva_work_exports/t02_v01_s00_input_locked_v2_100}"
LABEL="${LABEL:-100pct}"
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

SFM_OUT="${PACK}/colmap_sfm_locked"
POSE_EXPORT="${PACK}/pose_exports/colmap_${LABEL}"
# Overnight default: fresh remap. Set SKIP_TRAIN_IF_SPARSE=1 to resume.
FORCE_FRESH="${FORCE_FRESH:-1}"
SKIP_TRAIN_IF_SPARSE="${SKIP_TRAIN_IF_SPARSE:-0}"
REQUIRE_QC_PASS="${REQUIRE_QC_PASS:-1}"
MAX_IMAGE_SIZE="${MAX_IMAGE_SIZE:-1600}"

echo "=== Job ${SLURM_JOB_ID:-local} host=$(hostname) date=$(date -Is) ==="
echo "PACK=${PACK} SFM_OUT=${SFM_OUT} POSE_EXPORT=${POSE_EXPORT}"
echo "FORCE_FRESH=${FORCE_FRESH} SKIP_TRAIN_IF_SPARSE=${SKIP_TRAIN_IF_SPARSE}"

slurm_activate_conda "${CONDA_ENV:-ns2}"
module load gcc/11.4.0 2>/dev/null || true

SFM_ARGS=(
  --pack "${PACK}"
  --output "${SFM_OUT}"
  --num-threads 4
  --max-image-size "${MAX_IMAGE_SIZE}"
)
if [[ "${FORCE_FRESH}" == "1" ]]; then
  SFM_ARGS+=(--force-fresh)
elif [[ "${SKIP_TRAIN_IF_SPARSE}" == "1" ]]; then
  SFM_ARGS+=(--skip-train-if-sparse)
fi

python "${SCRIPT_DIR}/run_colmap_train_only_register.py" "${SFM_ARGS[@]}"

EXPORT_ARGS=(
  --pack "${PACK}"
  --sparse "${SFM_OUT}/sparse/0"
  --output "${POSE_EXPORT}"
)
if [[ "${REQUIRE_QC_PASS}" == "1" ]]; then
  EXPORT_ARGS+=(--require-qc-pass)
fi

python "${SCRIPT_DIR}/colmap_sparse_to_transforms.py" "${EXPORT_ARGS[@]}"

echo "=== COLMAP pose export ready: ${POSE_EXPORT}/transforms.json ==="
if [[ -f "${POSE_EXPORT}/colmap_pose_qc.json" ]]; then
  echo "QC:"
  python -c "import json; print(json.dumps(json.load(open('${POSE_EXPORT}/colmap_pose_qc.json')), indent=2))"
fi
