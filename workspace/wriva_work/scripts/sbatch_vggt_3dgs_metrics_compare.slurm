#!/bin/bash
#SBATCH -A spinquest_standard
#SBATCH -p gpu
#SBATCH --gres=gpu:1
#SBATCH -c 4
#SBATCH -t 4:00:00
#SBATCH -J vggt_3gs_m
#SBATCH -o slurm_logs/%x_%j.out
#SBATCH -e slurm_logs/%x_%j.err
#SBATCH --mem=32G
#
# PSNR / SSIM / LPIPS for splatfacto (VGGT bundle + COLMAP): 100% vs 75% scene.
# Uses run_nerf_metrics.py (same metric definitions as NeRF).
#
# Defaults: latest config under gs_outputs_colmap_v2 in each bundle.
#
#   sbatch sbatch_vggt_3dgs_metrics_compare.slurm
#
# Optional:
#   OUTPUT_SUBDIR=gs_outputs_colmap_v3 \
#   SCENE_100=/scratch/$USER/wriva/vggt_bundles/100pct \
#   SCENE_75=/scratch/$USER/wriva/vggt_bundles/75pct \
#   sbatch sbatch_vggt_3dgs_metrics_compare.slurm
#
# Note: If 100% and 75% were trained at different downscale_factor, aggregate
# metrics are not directly comparable — match OUTPUT_SUBDIR / training settings.

set -euo pipefail

: "${USER:=$(whoami)}"
SCENE_100="${SCENE_100:-/scratch/${USER}/wriva/vggt_bundles/100pct}"
SCENE_75="${SCENE_75:-/scratch/${USER}/wriva/vggt_bundles/75pct}"
OUTPUT_SUBDIR="${OUTPUT_SUBDIR:-gs_outputs_colmap_v2}"
SPLIT="${SPLIT:-test}"
TOP_K="${TOP_K:-10}"
CONDA_ENV="${CONDA_ENV:-ns2}"
CONDA_BASE="${CONDA_BASE:-}"
PYTHONNOUSERSITE="${PYTHONNOUSERSITE:-1}"
SCRIPT_DIR="/home/qzf7nj/nerf/wriva_work/scripts"
TAG="${SLURM_JOB_ID:-local}"

echo "=== Job ${SLURM_JOB_ID:-local} host=$(hostname) date=$(date -Is) ==="
echo "SCENE_100=${SCENE_100} SCENE_75=${SCENE_75} OUTPUT_SUBDIR=${OUTPUT_SUBDIR}"

CONFIG_100="$(find "${SCENE_100}/${OUTPUT_SUBDIR}" -name config.yml 2>/dev/null | sort | tail -1)"
CONFIG_75="$(find "${SCENE_75}/${OUTPUT_SUBDIR}" -name config.yml 2>/dev/null | sort | tail -1)"

if [[ -z "${CONFIG_100}" || ! -f "${CONFIG_100}" ]]; then
  echo "No config.yml under ${SCENE_100}/${OUTPUT_SUBDIR}" >&2
  exit 1
fi
if [[ -z "${CONFIG_75}" || ! -f "${CONFIG_75}" ]]; then
  echo "No config.yml under ${SCENE_75}/${OUTPUT_SUBDIR}" >&2
  exit 1
fi

echo "CONFIG_100=${CONFIG_100}"
echo "CONFIG_75=${CONFIG_75}"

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
module load gcc/11.4.0 2>/dev/null || true
module load cuda/12.4.1 2>/dev/null || true

METRICS_100="${SCENE_100}/metrics_3dgs"
METRICS_75="${SCENE_75}/metrics_3dgs"
mkdir -p "${METRICS_100}" "${METRICS_75}"

JSON_100="${METRICS_100}/splatfacto_100pct_${OUTPUT_SUBDIR}_${TAG}.json"
JSON_75="${METRICS_75}/splatfacto_75pct_${OUTPUT_SUBDIR}_${TAG}.json"
CSV_100="${METRICS_100}/splatfacto_100pct_${OUTPUT_SUBDIR}_${TAG}.csv"
CSV_75="${METRICS_75}/splatfacto_75pct_${OUTPUT_SUBDIR}_${TAG}.csv"
# Store comparison next to 100pct bundle (single place for both summaries)
DELTA_CSV="${SCENE_100}/metrics_3dgs/delta_100_vs_75_${OUTPUT_SUBDIR}_${TAG}.csv"
SUMMARY_TXT="${SCENE_100}/metrics_3dgs/summary_100_vs_75_${OUTPUT_SUBDIR}_${TAG}.txt"

echo "--- Metrics: 100% ---"
python "${SCRIPT_DIR}/run_nerf_metrics.py" \
  --load-config "${CONFIG_100}" \
  --output-json "${JSON_100}" \
  --output-csv "${CSV_100}" \
  --split "${SPLIT}" \
  --top-k "${TOP_K}"

echo "--- Metrics: 75% ---"
python "${SCRIPT_DIR}/run_nerf_metrics.py" \
  --load-config "${CONFIG_75}" \
  --output-json "${JSON_75}" \
  --output-csv "${CSV_75}" \
  --split "${SPLIT}" \
  --top-k "${TOP_K}"

echo "--- Compare (100% baseline -> 75% as 'improved' file order for deltas) ---"
# compare script: arg1 baseline, arg2 improved — here we want 100% vs 75%
# Positive dPSNR on 75% means 75% beat 100% on that view (unusual); usually 100% >= 75%.
python "${SCRIPT_DIR}/compare_nerf_metrics_json.py" \
  "${JSON_100}" \
  "${JSON_75}" \
  --csv "${DELTA_CSV}"

{
  echo "100% aggregate (JSON: ${JSON_100})"
  python3 -c "import json; d=json.load(open('${JSON_100}')); print(json.dumps(d.get('aggregate',{}), indent=2))"
  echo ""
  echo "75% aggregate (JSON: ${JSON_75})"
  python3 -c "import json; d=json.load(open('${JSON_75}')); print(json.dumps(d.get('aggregate',{}), indent=2))"
} > "${SUMMARY_TXT}"

echo "=== Done ==="
echo "100% JSON: ${JSON_100}"
echo "75%  JSON: ${JSON_75}"
echo "Per-view delta CSV (common stems only): ${DELTA_CSV}"
echo "Summary: ${SUMMARY_TXT}"
