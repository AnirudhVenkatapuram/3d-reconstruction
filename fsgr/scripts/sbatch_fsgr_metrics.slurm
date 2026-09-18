#!/bin/bash
#SBATCH --gres=gpu:1
#SBATCH --constraint=a6000
#SBATCH -c 4
#SBATCH -t 4:00:00
#SBATCH -J fsgr_metrics
#SBATCH -o slurm_logs/%x_%j.out
#SBATCH -e slurm_logs/%x_%j.err
#SBATCH --mem=32G
#
# Compute PSNR/SSIM/LPIPS for an FSGR run, in the same shape as the
# splatfacto / nerfacto locked-v2 metrics so paired_stems_metrics.py works
# unmodified.
#
#   export NERF_PACK=/scratch/$USER/wriva/wriva_work_exports/t02_v01_s00_input_locked_v2_100
#   sbatch ${REPO_ROOT:-$HOME/nerf}/fsgr/scripts/sbatch_fsgr_metrics.slurm

set -euo pipefail

: "${USER:=$(whoami)}"
PACK="${PACK:-${NERF_PACK:-/scratch/${USER}/wriva/wriva_work_exports/t02_v01_s00_input_locked_v2_100}}"
LABEL="${LABEL:-fsgr_explicit_100pct}"
OUTPUT_TAG="${OUTPUT_TAG:-fsgr_locked_v2}"
SPLIT="${SPLIT:-test}"
TOP_K="${TOP_K:-10}"
WRIVA_SCRIPTS="${WRIVA_SCRIPTS:-${REPO_ROOT:-$HOME/nerf}/wriva_work/scripts}"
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
WRIVA_SCRIPTS="${WRIVA_SCRIPTS:-${REPO_ROOT}/wriva_work/scripts}"

echo "=== Job ${SLURM_JOB_ID:-local} host=$(hostname) date=$(date -Is) ==="
echo "PACK=${PACK} LABEL=${LABEL} OUTPUT_TAG=${OUTPUT_TAG} REPO_ROOT=${REPO_ROOT}"

# shellcheck source=slurm_common.sh
source "${WRIVA_SCRIPTS}/slurm_common.sh"
slurm_activate_conda "${CONDA_ENV:-ns2}"
module load gcc/11.4.0 2>/dev/null || true
module load cuda/12.4.1 2>/dev/null || true

CONFIG="$(find "${PACK}/${OUTPUT_TAG}" -name config.yml 2>/dev/null | sort | tail -1)"
if [[ -z "${CONFIG}" || ! -f "${CONFIG}" ]]; then
  echo "No config.yml under ${PACK}/${OUTPUT_TAG}" >&2
  exit 2
fi
echo "CONFIG=${CONFIG}"

OUT_SUB="metrics_eval_locked_v2_explicit_split"
RUN_DIR="${PACK}/${OUT_SUB}"
mkdir -p "${RUN_DIR}"
TAG="${LABEL}_${SLURM_JOB_ID:-local}"
JSON_OUT="${RUN_DIR}/${TAG}.json"
CSV_OUT="${RUN_DIR}/${TAG}.csv"
RENDER_DIR="${RUN_DIR}/renders_${TAG}"

cd "${PACK}"
python "${WRIVA_SCRIPTS}/run_nerf_metrics.py" \
  --load-config "${CONFIG}" \
  --output-json "${JSON_OUT}" \
  --output-csv "${CSV_OUT}" \
  --split "${SPLIT}" \
  --top-k "${TOP_K}" \
  --render-dir "${RENDER_DIR}"
echo "JSON: ${JSON_OUT}"

# Optional pairing vs splatfacto (same pack), if its JSON exists.
SPLAT_JSON="$(ls "${RUN_DIR}"/splatfacto_explicit_*.json 2>/dev/null | sort | tail -1 || true)"
if [[ -n "${SPLAT_JSON}" && -f "${SPLAT_JSON}" ]]; then
  echo "Pairing FSGR vs splatfacto on the same stems..."
  python "${WRIVA_SCRIPTS}/paired_stems_metrics.py" "${JSON_OUT}" "${SPLAT_JSON}" \
    --label-a fsgr --label-b splat \
    --csv-out "${RUN_DIR}/paired_fsgr_vs_splat_${SLURM_JOB_ID:-local}.csv" \
    | tee "${RUN_DIR}/paired_fsgr_vs_splat_${SLURM_JOB_ID:-local}.txt" || true
fi

echo "=== done ==="
