#!/bin/bash
#SBATCH --gres=gpu:1
#SBATCH --constraint=a6000
#SBATCH -c 4
#SBATCH -t 4:00:00
#SBATCH -J vggt_locked_met
#SBATCH -o slurm_logs/%x_%j.out
#SBATCH -e slurm_logs/%x_%j.err
#SBATCH --mem=32G
#
# Metrics for VGGT-pose nerfacto + splatfacto (paper rows 5–6).
#
set -euo pipefail

: "${USER:=$(whoami)}"
PACK="${PACK:-/scratch/${USER}/wriva/wriva_work_exports/t02_v01_s00_input_locked_v2_100}"
LABEL="${LABEL:-100pct}"
SPLIT="${SPLIT:-test}"
TOP_K="${TOP_K:-10}"
CONDA_ENV="${CONDA_ENV:-ns2}"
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

NERF_SUB="${NERF_SUB:-outputs_vggt_locked_${LABEL}_nerf_i30k}"
SPLAT_SUB="${SPLAT_SUB:-gs_vggt_locked_${LABEL}}"
OUT_SUB="metrics_eval_locked_v2_explicit_split"

slurm_activate_conda "${CONDA_ENV:-ns2}"
module load gcc/11.4.0 2>/dev/null || true
module load cuda/12.4.1 2>/dev/null || true

run_metrics() {
  local CONFIG="$1"
  local METRIC_LABEL="$2"
  [[ -f "${CONFIG}" ]] || { echo "SKIP ${METRIC_LABEL}"; return 0; }
  local RUN_DIR="${PACK}/${OUT_SUB}"
  mkdir -p "${RUN_DIR}"
  local TAG="${METRIC_LABEL}_${SLURM_JOB_ID:-local}"
  cd "${PACK}"
  python "${SCRIPT_DIR}/run_nerf_metrics.py" \
    --load-config "${CONFIG}" \
    --output-json "${RUN_DIR}/${TAG}.json" \
    --output-csv "${RUN_DIR}/${TAG}.csv" \
    --split "${SPLIT}" --top-k "${TOP_K}" \
    --render-dir "${RUN_DIR}/renders_${TAG}"
}

NERF_CFG="$(find "${PACK}/${NERF_SUB}" -name config.yml 2>/dev/null | sort | tail -1)"
SPLAT_CFG="$(find "${PACK}/${SPLAT_SUB}" -name config.yml 2>/dev/null | sort | tail -1)"

run_metrics "${NERF_CFG}" "vggt_nerf_explicit_${LABEL}"
run_metrics "${SPLAT_CFG}" "vggt_splat_explicit_${LABEL}"
echo "=== done ==="
