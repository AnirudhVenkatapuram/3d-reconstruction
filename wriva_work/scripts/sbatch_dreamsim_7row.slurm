#!/bin/bash
#SBATCH -A spinquest_standard
#SBATCH -p gpu
#SBATCH --gres=gpu:1
#SBATCH --constraint=a6000
#SBATCH -c 4
#SBATCH -t 2:00:00
#SBATCH -J dreamsim_7row
#SBATCH -o slurm_logs/%x_%j.out
#SBATCH -e slurm_logs/%x_%j.err
#SBATCH --mem=32G
#
# Score DreamSim on the 7-row locked-v2 explicit-split renders (dedicated dreamsim env).
#
# Prefer --pair-dir when present; else fall back to eval_img composites.
#
#   sbatch wriva_work/scripts/sbatch_dreamsim_7row.slurm
#
set -euo pipefail

: "${USER:=$(whoami)}"
PACK100="${PACK100:-/scratch/${USER}/wriva/wriva_work_exports/t02_v01_s00_input_locked_v2_100}"
MET_DIR="${MET_DIR:-${PACK100}/metrics_eval_locked_v2_explicit_split}"
CONDA_ENV="${CONDA_ENV:-dreamsim}"
# venv on scratch is also acceptable (no conda activate needed if CONDA_ENV is a path)
DREAMSIM_PYTHON="${DREAMSIM_PYTHON:-}"
if [[ -z "${DREAMSIM_PYTHON}" ]]; then
  if [[ -x "/scratch/${USER}/conda/envs/${CONDA_ENV}/bin/python" ]]; then
    DREAMSIM_PYTHON="/scratch/${USER}/conda/envs/${CONDA_ENV}/bin/python"
  elif [[ -x "${HOME}/.conda/envs/${CONDA_ENV}/bin/python" ]]; then
    DREAMSIM_PYTHON="${HOME}/.conda/envs/${CONDA_ENV}/bin/python"
  fi
fi
PYTHONNOUSERSITE="${PYTHONNOUSERSITE:-1}"
SCRIPT_DIR="/home/qzf7nj/nerf/wriva_work/scripts"
DREAMSIM_CACHE_DIR="${DREAMSIM_CACHE_DIR:-/scratch/${USER}/models/dreamsim}"
export DREAMSIM_CACHE_DIR

echo "=== Job ${SLURM_JOB_ID:-local} host=$(hostname) date=$(date -Is) ==="
echo "MET_DIR=${MET_DIR} ENV=${CONDA_ENV} PYTHON=${DREAMSIM_PYTHON:-conda-activate}"

module load gcc/11.4.0 2>/dev/null || true
module load cuda/12.4.1 2>/dev/null || true
export PYTHONNOUSERSITE

if [[ -n "${DREAMSIM_PYTHON}" ]]; then
  PY="${DREAMSIM_PYTHON}"
else
  # shellcheck source=/dev/null
  source "${SCRIPT_DIR}/resolve_conda_base.sh"
  source "${CONDA_BASE}/etc/profile.d/conda.sh"
  conda activate "${CONDA_ENV}"
  PY=python
fi

score_one() {
  local LABEL="$1"
  local JSON_GLOB="$2"
  local RENDER_GLOB="$3"

  local JSON
  JSON="$(ls -1 ${MET_DIR}/${JSON_GLOB} 2>/dev/null | sort | tail -1 || true)"
  if [[ -z "${JSON}" || ! -f "${JSON}" ]]; then
    echo "SKIP ${LABEL}: no metrics json matching ${JSON_GLOB}" >&2
    return 0
  fi

  local PAIR_DIR RENDER_DIR
  PAIR_DIR="$(ls -d ${MET_DIR}/pairs_${RENDER_GLOB} 2>/dev/null | sort | tail -1 || true)"
  RENDER_DIR="$(ls -d ${MET_DIR}/renders_${RENDER_GLOB} 2>/dev/null | sort | tail -1 || true)"

  local OUT_JSON="${JSON%.json}_with_dreamsim.json"
  local OUT_CSV="${JSON%.json}_with_dreamsim.csv"
  echo "--- ${LABEL} ---"
  echo "JSON=${JSON}"

  if [[ -n "${PAIR_DIR}" && -d "${PAIR_DIR}" ]] && compgen -G "${PAIR_DIR}/gt_*" >/dev/null; then
    echo "Using pair-dir ${PAIR_DIR}"
    "${PY}" "${SCRIPT_DIR}/run_dreamsim_metrics.py" \
      --pair-dir "${PAIR_DIR}" \
      --metrics-json "${JSON}" \
      --output-json "${OUT_JSON}" \
      --output-csv "${OUT_CSV}"
  elif [[ -n "${RENDER_DIR}" && -d "${RENDER_DIR}" ]] && compgen -G "${RENDER_DIR}/eval_img_*.png" >/dev/null; then
    echo "Using composite-dir ${RENDER_DIR}"
    "${PY}" "${SCRIPT_DIR}/run_dreamsim_metrics.py" \
      --composite-dir "${RENDER_DIR}" \
      --metrics-json "${JSON}" \
      --stems-from-json \
      --output-json "${OUT_JSON}" \
      --output-csv "${OUT_CSV}"
  else
    echo "SKIP ${LABEL}: no pair-dir or composite renders" >&2
    return 0
  fi
}

# label, json glob, render/pair suffix glob
score_one "wriva_nerf" "nerfacto_explicit_100pct_*.json" "nerfacto_explicit_100pct_*"
score_one "wriva_3dgs" "splatfacto_explicit_100pct_*.json" "splatfacto_explicit_100pct_*"
score_one "colmap_nerf" "colmap_nerf_explicit_100pct_*.json" "colmap_nerf_explicit_100pct_*"
score_one "colmap_3dgs" "colmap_splat_explicit_100pct_*.json" "colmap_splat_explicit_100pct_*"
score_one "vggt_nerf" "vggt_nerf_explicit_100pct_*.json" "vggt_nerf_explicit_100pct_*"
score_one "vggt_3dgs" "vggt_splat_explicit_100pct_*.json" "vggt_splat_explicit_100pct_*"
score_one "fsgr" "fsgr_explicit_100pct_*.json" "fsgr_explicit_100pct_*"

echo "=== done ==="
