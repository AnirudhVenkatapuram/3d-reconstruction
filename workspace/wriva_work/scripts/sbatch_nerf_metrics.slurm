#!/bin/bash
#SBATCH -A spinquest_standard
#SBATCH -p gpu
#SBATCH --gres=gpu:1
#SBATCH -c 4
#SBATCH -t 4:00:00
#SBATCH -J nerf_metrics
#SBATCH -o slurm_logs/%x_%j.out
#SBATCH -e slurm_logs/%x_%j.err
#SBATCH --mem=32G
#
# Per-image PSNR / SSIM / LPIPS on the eval split (same definitions as ns-eval / Nerfacto).
#
#   NERF_PACK=/scratch/.../t02_v01_s00_input sbatch sbatch_nerf_metrics.slurm
#
# Optional env:
#   CONFIG=path/to/config.yml   (default: latest config.yml under NERF_PACK/outputs_ds${DOWNSCALE})
#   DOWNSCALE=8
#   SPLIT=test|val
#   TOP_K=10
#   OUT_DIR=subdir under NERF_PACK for JSON/CSV/renders (default: metrics_eval)

set -euo pipefail

: "${USER:=$(whoami)}"
NERF_PACK="${NERF_PACK:?Set NERF_PACK to the nerfstudio data pack root (contains transforms, outputs_*)}"
DOWNSCALE="${DOWNSCALE:-8}"
SPLIT="${SPLIT:-test}"
TOP_K="${TOP_K:-10}"
CONDA_ENV="${CONDA_ENV:-ns2}"
CONDA_BASE="${CONDA_BASE:-}"
PYTHONNOUSERSITE="${PYTHONNOUSERSITE:-1}"
SCRIPT_DIR="/home/qzf7nj/nerf/wriva_work/scripts"
OUT_DIR="${OUT_DIR:-metrics_eval}"

OUTPUT_DIR="${NERF_PACK}/outputs_ds${DOWNSCALE}"
CONFIG="${CONFIG:-$(find "${OUTPUT_DIR}" -name config.yml 2>/dev/null | sort | tail -1)}"

echo "=== Job ${SLURM_JOB_ID:-local} host=$(hostname) date=$(date -Is) ==="
echo "NERF_PACK=${NERF_PACK} CONFIG=${CONFIG} DOWNSCALE=${DOWNSCALE} SPLIT=${SPLIT} TOP_K=${TOP_K}"

if [[ -z "${CONFIG}" || ! -f "${CONFIG}" ]]; then
  echo "No config.yml found under ${OUTPUT_DIR}" >&2
  exit 1
fi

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

RUN_DIR="${NERF_PACK}/${OUT_DIR}"
mkdir -p "${RUN_DIR}"
TAG="ds${DOWNSCALE}_${SLURM_JOB_ID:-local}"
JSON_OUT="${RUN_DIR}/nerf_metrics_${TAG}.json"
CSV_OUT="${RUN_DIR}/nerf_metrics_${TAG}.csv"
RENDER_DIR="${RUN_DIR}/renders_${TAG}"

cd "${NERF_PACK}"
echo "Working directory: $(pwd)"

python "${SCRIPT_DIR}/run_nerf_metrics.py" \
  --load-config "${CONFIG}" \
  --output-json "${JSON_OUT}" \
  --output-csv "${CSV_OUT}" \
  --split "${SPLIT}" \
  --top-k "${TOP_K}" \
  --render-dir "${RENDER_DIR}"

echo "JSON: ${JSON_OUT}"
echo "CSV: ${CSV_OUT}"
echo "Renders: ${RENDER_DIR}"
