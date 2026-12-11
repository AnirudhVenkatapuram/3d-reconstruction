#!/bin/bash
#SBATCH -A spinquest_standard
#SBATCH -p gpu
#SBATCH --gres=gpu:1
#SBATCH --constraint=a6000
#SBATCH -c 4
#SBATCH -t 4:00:00
#SBATCH -J a2_exp_metrics
#SBATCH -o slurm_logs/%x_%j.out
#SBATCH -e slurm_logs/%x_%j.err
#SBATCH --mem=48G
#
# Metrics for experimental A2 pack (not paper Table 1).
#
#   export NERF_PACK=/scratch/$USER/wriva/wriva_work_exports/t04_v01_s00_input_exp_300
#   sbatch --dependency=afterok:NERF_JOB:SPLAT_JOB wriva_work/scripts/sbatch_a2_exp_metrics.slurm
#
set -euo pipefail

: "${USER:=$(whoami)}"
NERF_PACK="${NERF_PACK:-/scratch/${USER}/wriva/wriva_work_exports/t04_v01_s00_input_exp_300}"
NERF_SUB="${NERF_SUB:-outputs_ds4_exp_a2_i30k}"
SPLAT_SUB="${SPLAT_SUB:-gs_exp_a2}"
SPLIT="${SPLIT:-test}"
TOP_K="${TOP_K:-10}"
CONDA_ENV="${CONDA_ENV:-ns2}"
PYTHONNOUSERSITE="${PYTHONNOUSERSITE:-1}"
SCRIPT_DIR="/home/qzf7nj/nerf/wriva_work/scripts"

echo "=== Job ${SLURM_JOB_ID:-local} host=$(hostname) date=$(date -Is) ==="
echo "NERF_PACK=${NERF_PACK}"

# shellcheck source=/dev/null
source "${SCRIPT_DIR}/resolve_conda_base.sh"
source "${CONDA_BASE}/etc/profile.d/conda.sh"
conda_activate_robust "${CONDA_ENV}"
export PYTHONNOUSERSITE
module load gcc/11.4.0 2>/dev/null || true
module load cuda/12.4.1 2>/dev/null || true
python -c "import torch; print('env ok, torch', torch.__version__)"

OUT_SUB="metrics_eval_exp_a2"
RUN_DIR="${NERF_PACK}/${OUT_SUB}"
mkdir -p "${RUN_DIR}"

run_one() {
  local LABEL="$1"
  local CONFIG="$2"
  if [[ -z "${CONFIG}" || ! -f "${CONFIG}" ]]; then
    echo "SKIP ${LABEL}: missing config ${CONFIG:-<empty>}" >&2
    return 0
  fi
  local TAG="${LABEL}_${SLURM_JOB_ID:-local}"
  echo "--- ${LABEL} CONFIG=${CONFIG} ---"
  cd "${NERF_PACK}"
  python "${SCRIPT_DIR}/run_nerf_metrics.py" \
    --load-config "${CONFIG}" \
    --output-json "${RUN_DIR}/${TAG}.json" \
    --output-csv "${RUN_DIR}/${TAG}.csv" \
    --split "${SPLIT}" \
    --top-k "${TOP_K}" \
    --render-dir "${RUN_DIR}/renders_${TAG}" \
    --pair-dir "${RUN_DIR}/pairs_${TAG}"
}

NERF_CFG="$(find "${NERF_PACK}/${NERF_SUB}" -name config.yml 2>/dev/null | sort | tail -1 || true)"
SPLAT_CFG="$(find "${NERF_PACK}/${SPLAT_SUB}" -name config.yml 2>/dev/null | sort | tail -1 || true)"
run_one "nerfacto_exp_a2" "${NERF_CFG}"
run_one "splatfacto_exp_a2" "${SPLAT_CFG}"
echo "=== done ==="
