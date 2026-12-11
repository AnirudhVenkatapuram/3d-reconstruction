#!/bin/bash
#SBATCH -A spinquest_standard
#SBATCH -p gpu
#SBATCH --gres=gpu:1
#SBATCH -c 4
#SBATCH -t 4:00:00
#SBATCH -J locked_v2_metrics
#SBATCH -o slurm_logs/%x_%j.out
#SBATCH -e slurm_logs/%x_%j.err
#SBATCH --mem=32G
#
# Per-image PSNR/SSIM/LPIPS + GT|pred composites for protocol-v2 locked packs.
#
# Default: splatfacto only (both 100% and 75% train pools — same test set).
# After nerfacto training finishes, re-run with INCLUDE_NERFACTO=1.
#
#   sbatch /home/qzf7nj/nerf/wriva_work/scripts/sbatch_locked_v2_metrics.slurm
#
#   INCLUDE_NERFACTO=1 sbatch .../sbatch_locked_v2_metrics.slurm
#
set -euo pipefail

: "${USER:=$(whoami)}"
PACK100="${PACK100:-/scratch/${USER}/wriva/wriva_work_exports/t02_v01_s00_input_locked_v2_100}"
PACK75="${PACK75:-/scratch/${USER}/wriva/wriva_work_exports/t02_v01_s00_input_locked_v2_75}"
SPLIT="${SPLIT:-test}"
TOP_K="${TOP_K:-10}"
INCLUDE_NERFACTO="${INCLUDE_NERFACTO:-0}"
CONDA_ENV="${CONDA_ENV:-ns2}"
CONDA_BASE="${CONDA_BASE:-}"
PYTHONNOUSERSITE="${PYTHONNOUSERSITE:-1}"
SCRIPT_DIR="/home/qzf7nj/nerf/wriva_work/scripts"

echo "=== Job ${SLURM_JOB_ID:-local} host=$(hostname) date=$(date -Is) ==="
echo "PACK100=${PACK100} PACK75=${PACK75} INCLUDE_NERFACTO=${INCLUDE_NERFACTO}"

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

# Required for gsplat / splatfacto eval (otherwise run_nerf_metrics fails on splat)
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

  local OUT_SUB="metrics_eval_locked_v2"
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
  echo "Renders: ${RENDER_DIR}"
}

# --- Latest config.yml under each training output tree ---
SPLAT_CFG_100="$(find "${PACK100}/gs_locked_v2" -name config.yml 2>/dev/null | sort | tail -1)"
SPLAT_CFG_75="$(find "${PACK75}/gs_locked_v2" -name config.yml 2>/dev/null | sort | tail -1)"
NERF_CFG_100="$(find "${PACK100}/outputs_ds4_locked_v2_i30k" -name config.yml 2>/dev/null | sort | tail -1)"
NERF_CFG_75="$(find "${PACK75}/outputs_ds4_locked_v2_i30k" -name config.yml 2>/dev/null | sort | tail -1)"

run_metrics "${PACK100}" "splatfacto_locked_v2_100pct" "${SPLAT_CFG_100}"
run_metrics "${PACK75}" "splatfacto_locked_v2_75pct" "${SPLAT_CFG_75}"

if [[ "${INCLUDE_NERFACTO}" == "1" ]]; then
  run_metrics "${PACK100}" "nerfacto_locked_v2_100pct" "${NERF_CFG_100}"
  run_metrics "${PACK75}" "nerfacto_locked_v2_75pct" "${NERF_CFG_75}"
else
  echo "INCLUDE_NERFACTO=0 — skipping nerfacto (set INCLUDE_NERFACTO=1 when ds4_locked_v2_i30k training is done)."
fi

# Paired stems: splat 100 vs 75 (same test cameras)
JSON100="${PACK100}/metrics_eval_locked_v2/splatfacto_locked_v2_100pct_${SLURM_JOB_ID:-local}.json"
JSON75="${PACK75}/metrics_eval_locked_v2/splatfacto_locked_v2_75pct_${SLURM_JOB_ID:-local}.json"
if [[ -f "${JSON100}" && -f "${JSON75}" ]]; then
  echo "--- paired_stems_metrics (splat 100 vs 75) ---"
  python "${SCRIPT_DIR}/paired_stems_metrics.py" "${JSON100}" "${JSON75}" \
    --label-a splat_100 --label-b splat_75 \
    --csv-out "${PACK100}/metrics_eval_locked_v2/paired_splat_100_vs_75_${SLURM_JOB_ID:-local}.csv" \
    | tee "${PACK100}/metrics_eval_locked_v2/paired_splat_100_vs_75_${SLURM_JOB_ID:-local}.txt" || true
fi

if [[ "${INCLUDE_NERFACTO}" == "1" ]]; then
  NJ100="${PACK100}/metrics_eval_locked_v2/nerfacto_locked_v2_100pct_${SLURM_JOB_ID:-local}.json"
  NJ75="${PACK75}/metrics_eval_locked_v2/nerfacto_locked_v2_75pct_${SLURM_JOB_ID:-local}.json"
  if [[ -f "${NJ100}" && -f "${NJ75}" ]]; then
    echo "--- paired_stems_metrics (nerfacto 100 vs 75) ---"
    python "${SCRIPT_DIR}/paired_stems_metrics.py" "${NJ100}" "${NJ75}" \
      --label-a nerf_100 --label-b nerf_75 \
      --csv-out "${PACK100}/metrics_eval_locked_v2/paired_nerf_100_vs_75_${SLURM_JOB_ID:-local}.csv" \
      | tee "${PACK100}/metrics_eval_locked_v2/paired_nerf_100_vs_75_${SLURM_JOB_ID:-local}.txt" || true
  fi
fi

# Worst-k stem overlap (locked v2 JSONs from this job)
WORST_OUT="${SCRIPT_DIR}/../worst_k_overlap_locked_v2.md"
NJ100="${PACK100}/metrics_eval_locked_v2/nerfacto_locked_v2_100pct_${SLURM_JOB_ID:-local}.json"
NJ75="${PACK75}/metrics_eval_locked_v2/nerfacto_locked_v2_75pct_${SLURM_JOB_ID:-local}.json"
if [[ -f "${JSON100}" && -f "${JSON75}" ]]; then
  echo "--- worst_k_overlap.py -> ${WORST_OUT} ---"
  if [[ "${INCLUDE_NERFACTO}" == "1" && -f "${NJ100}" && -f "${NJ75}" ]]; then
    python "${SCRIPT_DIR}/worst_k_overlap.py" \
      "${NJ100}" "${JSON100}" "${NJ75}" "${JSON75}" \
      --labels nerfacto_100 splat_100 nerfacto_75 splat_75 \
      --k 5 --markdown-out "${WORST_OUT}" || true
  else
    python "${SCRIPT_DIR}/worst_k_overlap.py" \
      "${JSON100}" "${JSON75}" \
      --labels splat_100 splat_75 \
      --k 5 --markdown-out "${WORST_OUT}" || true
  fi
fi

echo "=== done ==="
