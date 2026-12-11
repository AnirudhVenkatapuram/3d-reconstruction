#!/bin/bash
#SBATCH -A spinquest_standard
#SBATCH -p gpu
#SBATCH --gres=gpu:1
#SBATCH --constraint=a6000
#SBATCH -c 4
#SBATCH -t 4:00:00
#SBATCH -J wriva_rerender_pairs
#SBATCH -o slurm_logs/%x_%j.out
#SBATCH -e slurm_logs/%x_%j.err
#SBATCH --mem=48G
#
# Re-run ns2 metrics with --pair-dir for any of the 7 rows that have a live config.yml.
# Needed when older render dirs are incomplete or lack separate GT/pred dumps.
#
#   sbatch wriva_work/scripts/sbatch_rerender_7row_pairs.slurm
#
set -euo pipefail

: "${USER:=$(whoami)}"
PACK100="${PACK100:-/scratch/${USER}/wriva/wriva_work_exports/t02_v01_s00_input_locked_v2_100}"
MET_DIR="${PACK100}/metrics_eval_locked_v2_explicit_split"
SPLIT="${SPLIT:-test}"
TOP_K="${TOP_K:-10}"
CONDA_ENV="${CONDA_ENV:-ns2}"
PYTHONNOUSERSITE="${PYTHONNOUSERSITE:-1}"
SCRIPT_DIR="/home/qzf7nj/nerf/wriva_work/scripts"

echo "=== Job ${SLURM_JOB_ID:-local} host=$(hostname) date=$(date -Is) ==="

# shellcheck source=/dev/null
source "${SCRIPT_DIR}/resolve_conda_base.sh"
source "${CONDA_BASE}/etc/profile.d/conda.sh"
conda_activate_robust "${CONDA_ENV}"
export PYTHONNOUSERSITE
module load gcc/11.4.0 2>/dev/null || true
module load cuda/12.4.1 2>/dev/null || true
python -c "import torch; print('env ok, torch', torch.__version__)"

mkdir -p "${MET_DIR}"
cd "${PACK100}"

run_cfg() {
  local LABEL="$1"
  local CONFIG="$2"
  if [[ -z "${CONFIG}" || ! -f "${CONFIG}" ]]; then
    echo "SKIP ${LABEL}: no config" >&2
    return 0
  fi
  local TAG="${LABEL}_${SLURM_JOB_ID:-local}"
  echo "--- ${LABEL} ${CONFIG} ---"
  python "${SCRIPT_DIR}/run_nerf_metrics.py" \
    --load-config "${CONFIG}" \
    --output-json "${MET_DIR}/${TAG}.json" \
    --output-csv "${MET_DIR}/${TAG}.csv" \
    --split "${SPLIT}" \
    --top-k "${TOP_K}" \
    --render-dir "${MET_DIR}/renders_${TAG}" \
    --pair-dir "${MET_DIR}/pairs_${TAG}"
}

# Prefer newest known configs for each row.
run_cfg "nerfacto_explicit_100pct" \
  "$(find "${PACK100}/outputs_ds4_locked_v2_explicit_split_i30k" -name config.yml 2>/dev/null | sort | tail -1 || true)"
run_cfg "splatfacto_explicit_100pct" \
  "$(find "${PACK100}/gs_locked_v2_explicit_split" -name config.yml 2>/dev/null | sort | tail -1 || true)"
run_cfg "colmap_nerf_explicit_100pct" \
  "$(find "${PACK100}/outputs_colmap_locked_100pct_nerf_i30k" -name config.yml 2>/dev/null | sort | tail -1 || true)"
run_cfg "colmap_splat_explicit_100pct" \
  "$(find "${PACK100}/gs_colmap_locked_100pct" -name config.yml 2>/dev/null | sort | tail -1 || true)"
run_cfg "vggt_nerf_explicit_100pct" \
  "$(find "${PACK100}/outputs_vggt_locked_100pct_nerf_i30k" -name config.yml 2>/dev/null | sort | tail -1 || true)"
run_cfg "vggt_splat_explicit_100pct" \
  "$(find "${PACK100}/gs_vggt_locked_100pct" -name config.yml 2>/dev/null | sort | tail -1 || true)"
run_cfg "fsgr_explicit_100pct" \
  "$(find "${PACK100}/fsgr_locked_v2" -name config.yml 2>/dev/null | sort | tail -1 || true)"

echo "=== done ==="
