#!/bin/bash
#SBATCH --gres=gpu:1
#SBATCH -c 4
#SBATCH -t 4:00:00
#SBATCH -J colmap_locked_met
#SBATCH -o slurm_logs/%x_%j.out
#SBATCH -e slurm_logs/%x_%j.err
#SBATCH --mem=32G
#
# Metrics for COLMAP-pose nerfacto + splatfacto (paper rows 3–4).
#
#   PACK=.../t02_v01_s00_input_locked_v2_100 LABEL=100pct \
#   sbatch sbatch_colmap_locked_v2_metrics.slurm
#
set -euo pipefail

: "${USER:=$(whoami)}"
PACK="${PACK:-/scratch/${USER}/wriva/wriva_work_exports/t02_v01_s00_input_locked_v2_100}"
LABEL="${LABEL:-100pct}"
DOWNSCALE="${DOWNSCALE:-4}"
SPLIT="${SPLIT:-test}"
TOP_K="${TOP_K:-10}"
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

NERF_SUB="${NERF_SUB:-outputs_colmap_locked_${LABEL}_nerf_i30k}"
SPLAT_SUB="${SPLAT_SUB:-gs_colmap_locked_${LABEL}}"
OUT_SUB="metrics_eval_locked_v2_explicit_split"

echo "=== Job ${SLURM_JOB_ID:-local} host=$(hostname) date=$(date -Is) ==="

slurm_activate_conda "${CONDA_ENV:-ns2}"
module load gcc/11.4.0 2>/dev/null || true
module load cuda/12.4.1 2>/dev/null || true

run_metrics() {
  local CONFIG="$1"
  local METRIC_LABEL="$2"
  if [[ ! -f "${CONFIG}" ]]; then
    echo "SKIP ${METRIC_LABEL}: no config at ${CONFIG}" >&2
    return 0
  fi
  local RUN_DIR="${PACK}/${OUT_SUB}"
  mkdir -p "${RUN_DIR}"
  local TAG="${METRIC_LABEL}_${SLURM_JOB_ID:-local}"
  local JSON_OUT="${RUN_DIR}/${TAG}.json"
  local CSV_OUT="${RUN_DIR}/${TAG}.csv"
  local RENDER_DIR="${RUN_DIR}/renders_${TAG}"
  echo "--- ${METRIC_LABEL} ---"
  cd "${PACK}"
  python "${SCRIPT_DIR}/run_nerf_metrics.py" \
    --load-config "${CONFIG}" \
    --output-json "${JSON_OUT}" \
    --output-csv "${CSV_OUT}" \
    --split "${SPLIT}" \
    --top-k "${TOP_K}" \
    --render-dir "${RENDER_DIR}"
  echo "JSON: ${JSON_OUT}"
}

NERF_CFG="$(find "${PACK}/${NERF_SUB}" -name config.yml 2>/dev/null | sort | tail -1)"
SPLAT_CFG="$(find "${PACK}/${SPLAT_SUB}" -name config.yml 2>/dev/null | sort | tail -1)"

run_metrics "${NERF_CFG}" "colmap_nerf_explicit_${LABEL}"
run_metrics "${SPLAT_CFG}" "colmap_splat_explicit_${LABEL}"

echo "=== done ==="
