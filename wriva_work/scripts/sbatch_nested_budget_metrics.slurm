#!/bin/bash
#SBATCH --gres=gpu:1
#SBATCH -c 4
#SBATCH -t 4:00:00
#SBATCH -J nested_metrics
#SBATCH -o slurm_logs/%x_%j.out
#SBATCH -e slurm_logs/%x_%j.err
#SBATCH --mem=32G
#
# Metrics for nested capture-budget WRIVA rows (nerfacto + splatfacto on 100/90/75).
#
set -euo pipefail

: "${USER:=$(whoami)}"
EXPORTS="${EXPORTS:-/scratch/${USER}/wriva/wriva_work_exports}"
PACK100="${PACK100:-${EXPORTS}/t02_v01_s00_input_nested_100}"
PACK90="${PACK90:-${EXPORTS}/t02_v01_s00_input_nested_90}"
PACK75="${PACK75:-${EXPORTS}/t02_v01_s00_input_nested_75}"
DOWNSCALE="${DOWNSCALE:-4}"
SPLAT_SUB="${SPLAT_SUB:-gs_nested}"
NERF_SUB="${NERF_SUB:-outputs_ds${DOWNSCALE}_nested_i30k}"
SPLIT="${SPLIT:-test}"
TOP_K="${TOP_K:-10}"
INCLUDE_NERFACTO="${INCLUDE_NERFACTO:-1}"
CONDA_ENV="${CONDA_ENV:-ns2}"
PYTHONNOUSERSITE="${PYTHONNOUSERSITE:-1}"
# Slurm copies this script to spool — do not use dirname(BASH_SOURCE) alone.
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

echo "=== Job ${SLURM_JOB_ID:-local} host=$(hostname) date=$(date -Is) ==="

slurm_activate_conda "${CONDA_ENV}"
module load gcc/11.4.0 2>/dev/null || true
module load cuda/12.4.1 2>/dev/null || true

run_metrics() {
  local PACK_DIR="$1"
  local LABEL="$2"
  local CONFIG="$3"

  if [[ -z "${CONFIG}" || ! -f "${CONFIG}" ]]; then
    echo "SKIP ${LABEL}: no config at ${CONFIG:-<empty>}" >&2
    return 0
  fi

  local OUT_SUB="metrics_eval_locked_v2_explicit_split"
  local RUN_DIR="${PACK_DIR}/${OUT_SUB}"
  mkdir -p "${RUN_DIR}"
  local TAG="${LABEL}_${SLURM_JOB_ID:-local}"
  local JSON_OUT="${RUN_DIR}/${TAG}.json"
  local CSV_OUT="${RUN_DIR}/${TAG}.csv"
  local RENDER_DIR="${RUN_DIR}/renders_${TAG}"

  echo "--- ${LABEL} ---"
  echo "CONFIG=${CONFIG}"
  cd "${PACK_DIR}"
  python "${SCRIPT_DIR}/run_nerf_metrics.py" \
    --load-config "${CONFIG}" \
    --output-json "${JSON_OUT}" \
    --output-csv "${CSV_OUT}" \
    --split "${SPLIT}" \
    --top-k "${TOP_K}" \
    --render-dir "${RENDER_DIR}"
  echo "JSON: ${JSON_OUT}"
}

for BUDGET in 100 90 75; do
  case "${BUDGET}" in
    100) PACK="${PACK100}" ;;
    90) PACK="${PACK90}" ;;
    75) PACK="${PACK75}" ;;
  esac
  SPLAT_CFG="$(find "${PACK}/${SPLAT_SUB}" -name config.yml 2>/dev/null | sort | tail -1 || true)"
  NERF_CFG="$(find "${PACK}/${NERF_SUB}" -name config.yml 2>/dev/null | sort | tail -1 || true)"
  run_metrics "${PACK}" "splatfacto_explicit_nested_${BUDGET}pct" "${SPLAT_CFG}"
  if [[ "${INCLUDE_NERFACTO}" == "1" ]]; then
    run_metrics "${PACK}" "nerfacto_explicit_nested_${BUDGET}pct" "${NERF_CFG}"
  fi
done

# Paired stem deltas across nested budgets (same test stems — valid subtraction)
MET100="${PACK100}/metrics_eval_locked_v2_explicit_split"
for METHOD in splatfacto nerfacto; do
  [[ "${METHOD}" == "nerfacto" && "${INCLUDE_NERFACTO}" != "1" ]] && continue
  J100="$(ls -1 "${MET100}/${METHOD}_explicit_nested_100pct_${SLURM_JOB_ID:-local}.json" 2>/dev/null || true)"
  J90="$(ls -1 "${PACK90}/metrics_eval_locked_v2_explicit_split/${METHOD}_explicit_nested_90pct_${SLURM_JOB_ID:-local}.json" 2>/dev/null || true)"
  J75="$(ls -1 "${PACK75}/metrics_eval_locked_v2_explicit_split/${METHOD}_explicit_nested_75pct_${SLURM_JOB_ID:-local}.json" 2>/dev/null || true)"
  if [[ -n "${J100}" && -n "${J90}" && -f "${J100}" && -f "${J90}" ]]; then
    python "${SCRIPT_DIR}/paired_stems_metrics.py" "${J100}" "${J90}" \
      --label-a "${METHOD}_nested_100" --label-b "${METHOD}_nested_90" \
      --csv-out "${MET100}/paired_${METHOD}_nested_100_vs_90_${SLURM_JOB_ID:-local}.csv" \
      | tee "${MET100}/paired_${METHOD}_nested_100_vs_90_${SLURM_JOB_ID:-local}.txt" || true
  fi
  if [[ -n "${J100}" && -n "${J75}" && -f "${J100}" && -f "${J75}" ]]; then
    python "${SCRIPT_DIR}/paired_stems_metrics.py" "${J100}" "${J75}" \
      --label-a "${METHOD}_nested_100" --label-b "${METHOD}_nested_75" \
      --csv-out "${MET100}/paired_${METHOD}_nested_100_vs_75_${SLURM_JOB_ID:-local}.csv" \
      | tee "${MET100}/paired_${METHOD}_nested_100_vs_75_${SLURM_JOB_ID:-local}.txt" || true
  fi
done

echo "=== done ==="
