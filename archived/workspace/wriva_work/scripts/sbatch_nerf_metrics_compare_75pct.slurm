#!/bin/bash
#SBATCH -A spinquest_standard
#SBATCH -p gpu
#SBATCH --gres=gpu:1
#SBATCH -c 4
#SBATCH -t 4:00:00
#SBATCH -J nerf_75_cmp
#SBATCH -o slurm_logs/%x_%j.out
#SBATCH -e slurm_logs/%x_%j.err
#SBATCH --mem=32G
#
# Run PSNR/SSIM/LPIPS for 75% WRIVA pack: regular (outputs_ds8) vs quality (outputs_ds4_qlt),
# then compare JSONs with compare_nerf_metrics_json.py.
#
#   sbatch sbatch_nerf_metrics_compare_75pct.slurm
#
# Optional: NERF_PACK=/scratch/$USER/wriva/.../t02_v01_s00_input_75pct

set -euo pipefail

: "${USER:=$(whoami)}"
NERF_PACK="${NERF_PACK:-/scratch/${USER}/wriva/wriva_work_exports/t02_v01_s00_input_75pct}"
SPLIT="${SPLIT:-test}"
TOP_K="${TOP_K:-10}"
CONDA_ENV="${CONDA_ENV:-ns2}"
CONDA_BASE="${CONDA_BASE:-}"
PYTHONNOUSERSITE="${PYTHONNOUSERSITE:-1}"
SCRIPT_DIR="/home/qzf7nj/nerf/wriva_work/scripts"
METRICS_DIR="${NERF_PACK}/metrics_eval"
TAG="${SLURM_JOB_ID:-local}"

echo "=== Job ${SLURM_JOB_ID:-local} host=$(hostname) date=$(date -Is) ==="
echo "NERF_PACK=${NERF_PACK}"

if [[ ! -f "${NERF_PACK}/transforms.json" ]]; then
  echo "Missing ${NERF_PACK}/transforms.json" >&2
  exit 1
fi

CONFIG_DS8="$(find "${NERF_PACK}/outputs_ds8" -name config.yml 2>/dev/null | sort | tail -1)"
CONFIG_QLT="$(find "${NERF_PACK}/outputs_ds4_qlt" -name config.yml 2>/dev/null | sort | tail -1)"

if [[ -z "${CONFIG_DS8}" || ! -f "${CONFIG_DS8}" ]]; then
  echo "No config.yml under ${NERF_PACK}/outputs_ds8" >&2
  exit 1
fi
if [[ -z "${CONFIG_QLT}" || ! -f "${CONFIG_QLT}" ]]; then
  echo "No config.yml under ${NERF_PACK}/outputs_ds4_qlt" >&2
  exit 1
fi

echo "CONFIG_DS8=${CONFIG_DS8}"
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

# Config YAML uses data: . relative to the nerfstudio pack — must run from here.
cd "${NERF_PACK}"
echo "Working directory: $(pwd)"

mkdir -p "${METRICS_DIR}"

JSON_BASE="${METRICS_DIR}/nerf_75pct_ds8_baseline_${TAG}.json"
JSON_QLT="${METRICS_DIR}/nerf_75pct_ds4_qlt_${TAG}.json"
CSV_BASE="${METRICS_DIR}/nerf_75pct_ds8_baseline_${TAG}.csv"
CSV_QLT="${METRICS_DIR}/nerf_75pct_ds4_qlt_${TAG}.csv"
CSV_DELTA="${METRICS_DIR}/delta_ds8_to_ds4qlt_${TAG}.csv"

echo "--- Metrics: baseline (ds8) ---"
python "${SCRIPT_DIR}/run_nerf_metrics.py" \
  --load-config "${CONFIG_DS8}" \
  --output-json "${JSON_BASE}" \
  --output-csv "${CSV_BASE}" \
  --split "${SPLIT}" \
  --top-k "${TOP_K}"

echo "--- Metrics: quality (ds4 qlt) ---"
python "${SCRIPT_DIR}/run_nerf_metrics.py" \
  --load-config "${CONFIG_QLT}" \
  --output-json "${JSON_QLT}" \
  --output-csv "${CSV_QLT}" \
  --split "${SPLIT}" \
  --top-k "${TOP_K}"

echo "--- Compare (baseline vs improved) ---"
python "${SCRIPT_DIR}/compare_nerf_metrics_json.py" \
  "${JSON_BASE}" \
  "${JSON_QLT}" \
  --csv "${CSV_DELTA}"

echo "=== Done ==="
echo "JSON baseline: ${JSON_BASE}"
echo "JSON qlt:      ${JSON_QLT}"
echo "Delta CSV:     ${CSV_DELTA}"
