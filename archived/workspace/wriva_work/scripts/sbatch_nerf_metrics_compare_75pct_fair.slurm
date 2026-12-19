#!/bin/bash
#SBATCH -A spinquest_standard
#SBATCH -p gpu
#SBATCH --gres=gpu:1
#SBATCH -c 4
#SBATCH -t 4:00:00
#SBATCH -J nerf_75_fair
#SBATCH -o slurm_logs/%x_%j.out
#SBATCH -e slurm_logs/%x_%j.err
#SBATCH --mem=32G
#
# Fair PSNR/SSIM/LPIPS: both models trained at downscale 4 (images_4), so eval
# uses the same GT resolution. Default pair:
#   - outputs_ds4_i30k  (30k iters, matched budget to original ds8 run)
#   - outputs_ds4_qlt   (40k iters)
#
# Train the baseline first:
#   sbatch sbatch_nerf_train_75pct_ds4_matched.slurm
#
# Optional env overrides:
#   BASE_TAG=i30k QLT_TAG=qlt SPLIT=test sbatch sbatch_nerf_metrics_compare_75pct_fair.slurm

set -euo pipefail

: "${USER:=$(whoami)}"
NERF_PACK="${NERF_PACK:-/scratch/${USER}/wriva/wriva_work_exports/t02_v01_s00_input_75pct}"
BASE_TAG="${BASE_TAG:-i30k}"
QLT_TAG="${QLT_TAG:-qlt}"
SPLIT="${SPLIT:-test}"
TOP_K="${TOP_K:-10}"
CONDA_ENV="${CONDA_ENV:-ns2}"
CONDA_BASE="${CONDA_BASE:-}"
PYTHONNOUSERSITE="${PYTHONNOUSERSITE:-1}"
SCRIPT_DIR="/home/qzf7nj/nerf/wriva_work/scripts"
METRICS_DIR="${NERF_PACK}/metrics_eval"
TAG="${SLURM_JOB_ID:-local}"

echo "=== Job ${SLURM_JOB_ID:-local} host=$(hostname) date=$(date -Is) ==="
echo "NERF_PACK=${NERF_PACK} BASE_TAG=${BASE_TAG} QLT_TAG=${QLT_TAG}"

if [[ ! -f "${NERF_PACK}/transforms.json" ]]; then
  echo "Missing ${NERF_PACK}/transforms.json" >&2
  exit 1
fi

OUT_BASE="${NERF_PACK}/outputs_ds4_${BASE_TAG}"
OUT_QLT="${NERF_PACK}/outputs_ds4_${QLT_TAG}"

CONFIG_BASE="$(find "${OUT_BASE}" -name config.yml 2>/dev/null | sort | tail -1)"
CONFIG_QLT="$(find "${OUT_QLT}" -name config.yml 2>/dev/null | sort | tail -1)"

if [[ -z "${CONFIG_BASE}" || ! -f "${CONFIG_BASE}" ]]; then
  echo "No config.yml under ${OUT_BASE} — train first: sbatch sbatch_nerf_train_75pct_ds4_matched.slurm" >&2
  exit 1
fi
if [[ -z "${CONFIG_QLT}" || ! -f "${CONFIG_QLT}" ]]; then
  echo "No config.yml under ${OUT_QLT} — need outputs_ds4_${QLT_TAG}" >&2
  exit 1
fi

echo "CONFIG_BASE=${CONFIG_BASE}"
echo "CONFIG_QLT=${CONFIG_QLT}"

if [[ -z "${CONDA_BASE}" ]]; then
  if command -v conda >/dev/null 2>&1; then
    CONDA_BASE="$(conda info --base)"
  elif [[ -f "/sfs/weka/applications/202506_build/software/standard/core/miniforge/24.3.0-py3.11/etc/profile.d/conda.sh" ]]; then
    CONDA_BASE="/sfs/weka/applications/202506_build/software/standard/core/miniforge/24.3.0-py3.11"
  else
    echo "CONDA_BASE not set and conda not found." >&2
    exit 1
  fi
fi

source "${CONDA_BASE}/etc/profile.d/conda.sh"
conda activate "${CONDA_ENV}"
export PYTHONNOUSERSITE

cd "${NERF_PACK}"
echo "Working directory: $(pwd)"

mkdir -p "${METRICS_DIR}"

JSON_BASE="${METRICS_DIR}/nerf_75pct_ds4_${BASE_TAG}_${TAG}.json"
JSON_QLT="${METRICS_DIR}/nerf_75pct_ds4_${QLT_TAG}_${TAG}.json"
CSV_BASE="${METRICS_DIR}/nerf_75pct_ds4_${BASE_TAG}_${TAG}.csv"
CSV_QLT="${METRICS_DIR}/nerf_75pct_ds4_${QLT_TAG}_${TAG}.csv"
CSV_DELTA="${METRICS_DIR}/delta_ds4_${BASE_TAG}_to_ds4_${QLT_TAG}_${TAG}.csv"

echo "--- Metrics: ds4 ${BASE_TAG} (same images_4 GT as qlt) ---"
python "${SCRIPT_DIR}/run_nerf_metrics.py" \
  --load-config "${CONFIG_BASE}" \
  --output-json "${JSON_BASE}" \
  --output-csv "${CSV_BASE}" \
  --split "${SPLIT}" \
  --top-k "${TOP_K}"

echo "--- Metrics: ds4 ${QLT_TAG} ---"
python "${SCRIPT_DIR}/run_nerf_metrics.py" \
  --load-config "${CONFIG_QLT}" \
  --output-json "${JSON_QLT}" \
  --output-csv "${CSV_QLT}" \
  --split "${SPLIT}" \
  --top-k "${TOP_K}"

echo "--- Compare (baseline -> qlt); positive dPSNR means qlt better ---"
python "${SCRIPT_DIR}/compare_nerf_metrics_json.py" \
  "${JSON_BASE}" \
  "${JSON_QLT}" \
  --csv "${CSV_DELTA}"

echo "=== Done ==="
echo "JSON ${BASE_TAG}: ${JSON_BASE}"
echo "JSON ${QLT_TAG}:  ${JSON_QLT}"
echo "Delta CSV:        ${CSV_DELTA}"
