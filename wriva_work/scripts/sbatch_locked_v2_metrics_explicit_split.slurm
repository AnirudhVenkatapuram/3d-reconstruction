#!/bin/bash
#SBATCH -A spinquest_standard
#SBATCH -p gpu
#SBATCH --gres=gpu:1
#SBATCH -c 4
#SBATCH -t 4:00:00
#SBATCH -J lv2_exsplit_met
#SBATCH -o slurm_logs/%x_%j.out
#SBATCH -e slurm_logs/%x_%j.err
#SBATCH --mem=32G
#
# Metrics for explicit-split retrains (outputs_ds*_locked_v2_explicit_split_i30k, gs_locked_v2_explicit_split).
# Submit after sbatch_locked_v2_retrain_explicit_split_array.slurm completes.
#
#   INCLUDE_NERFACTO=1 sbatch .../sbatch_locked_v2_metrics_explicit_split.slurm
#
set -euo pipefail

: "${USER:=$(whoami)}"
PACK100="${PACK100:-/scratch/${USER}/wriva/wriva_work_exports/t02_v01_s00_input_locked_v2_100}"
PACK75="${PACK75:-/scratch/${USER}/wriva/wriva_work_exports/t02_v01_s00_input_locked_v2_75}"
DOWNSCALE="${DOWNSCALE:-4}"
SPLAT_SUB="${SPLAT_SUB:-gs_locked_v2_explicit_split}"
NERF_SUB="${NERF_SUB:-outputs_ds${DOWNSCALE}_locked_v2_explicit_split_i30k}"
SPLIT="${SPLIT:-test}"
TOP_K="${TOP_K:-10}"
INCLUDE_NERFACTO="${INCLUDE_NERFACTO:-1}"
CONDA_ENV="${CONDA_ENV:-ns2}"
CONDA_BASE="${CONDA_BASE:-}"
PYTHONNOUSERSITE="${PYTHONNOUSERSITE:-1}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

echo "=== Job ${SLURM_JOB_ID:-local} host=$(hostname) date=$(date -Is) ==="
echo "PACK100=${PACK100} PACK75=${PACK75} SPLAT_SUB=${SPLAT_SUB} NERF_SUB=${NERF_SUB}"

if [[ -z "${CONDA_BASE}" ]]; then
  if command -v conda >/dev/null 2>&1; then
    CONDA_BASE="$(conda info --base)"
  elif [[ -f "/sfs/weka/applications/202506_build/software/standard/core/miniforge/24.3.0-py3.11/etc/profile.d/conda.sh" ]]; then
    CONDA_BASE="/sfs/weka/applications/202506_build/software/standard/core/miniforge/24.3.0-py3.11"
  else
    echo "CONDA_BASE not set and conda not found." >&2; exit 1
  fi
fi

source "${CONDA_BASE}/etc/profile.d/conda.sh"
conda activate "${CONDA_ENV}"
export PYTHONNOUSERSITE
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

SPLAT_CFG_100="$(find "${PACK100}/${SPLAT_SUB}" -name config.yml 2>/dev/null | sort | tail -1)"
SPLAT_CFG_75="$(find "${PACK75}/${SPLAT_SUB}" -name config.yml 2>/dev/null | sort | tail -1)"
NERF_CFG_100="$(find "${PACK100}/${NERF_SUB}" -name config.yml 2>/dev/null | sort | tail -1)"
NERF_CFG_75="$(find "${PACK75}/${NERF_SUB}" -name config.yml 2>/dev/null | sort | tail -1)"

run_metrics "${PACK100}" "splatfacto_explicit_100pct" "${SPLAT_CFG_100}"
run_metrics "${PACK75}" "splatfacto_explicit_75pct" "${SPLAT_CFG_75}"

if [[ "${INCLUDE_NERFACTO}" == "1" ]]; then
  run_metrics "${PACK100}" "nerfacto_explicit_100pct" "${NERF_CFG_100}"
  run_metrics "${PACK75}" "nerfacto_explicit_75pct" "${NERF_CFG_75}"
fi

JSON100="${PACK100}/metrics_eval_locked_v2_explicit_split/splatfacto_explicit_100pct_${SLURM_JOB_ID:-local}.json"
JSON75="${PACK75}/metrics_eval_locked_v2_explicit_split/splatfacto_explicit_75pct_${SLURM_JOB_ID:-local}.json"
if [[ -f "${JSON100}" && -f "${JSON75}" ]]; then
  python "${SCRIPT_DIR}/paired_stems_metrics.py" "${JSON100}" "${JSON75}" \
    --label-a splat_100 --label-b splat_75 \
    --csv-out "${PACK100}/metrics_eval_locked_v2_explicit_split/paired_splat_100_vs_75_${SLURM_JOB_ID:-local}.csv" \
    | tee "${PACK100}/metrics_eval_locked_v2_explicit_split/paired_splat_100_vs_75_${SLURM_JOB_ID:-local}.txt" || true
fi

if [[ "${INCLUDE_NERFACTO}" == "1" ]]; then
  NJ100="${PACK100}/metrics_eval_locked_v2_explicit_split/nerfacto_explicit_100pct_${SLURM_JOB_ID:-local}.json"
  NJ75="${PACK75}/metrics_eval_locked_v2_explicit_split/nerfacto_explicit_75pct_${SLURM_JOB_ID:-local}.json"
  if [[ -f "${NJ100}" && -f "${NJ75}" ]]; then
    python "${SCRIPT_DIR}/paired_stems_metrics.py" "${NJ100}" "${NJ75}" \
      --label-a nerf_100 --label-b nerf_75 \
      --csv-out "${PACK100}/metrics_eval_locked_v2_explicit_split/paired_nerf_100_vs_75_${SLURM_JOB_ID:-local}.csv" \
      | tee "${PACK100}/metrics_eval_locked_v2_explicit_split/paired_nerf_100_vs_75_${SLURM_JOB_ID:-local}.txt" || true
  fi
fi

echo "=== done ==="
