#!/bin/bash
#SBATCH -A spinquest_standard
#SBATCH -p gpu
#SBATCH --gres=gpu:1
#SBATCH -c 4
#SBATCH -t 4:00:00
#SBATCH -J worst_stills
#SBATCH -o slurm_logs/%x_%j.out
#SBATCH -e slurm_logs/%x_%j.err
#SBATCH --mem=32G
#
# Export GT|pred composites for all test views (run_nerf_metrics --render-dir).
# Use TOP_K=5 to match worst-k lists in metrics JSON; pick figures from render dirs.
#
#   sbatch sbatch_worst_view_stills.slurm
#
# Optional env:
#   TOP_K=5  CONDA_ENV=ns2

set -euo pipefail

: "${USER:=$(whoami)}"
TOP_K="${TOP_K:-5}"
SPLIT="${SPLIT:-test}"
CONDA_ENV="${CONDA_ENV:-ns2}"
CONDA_BASE="${CONDA_BASE:-}"
PYTHONNOUSERSITE="${PYTHONNOUSERSITE:-1}"
SCRIPT_DIR="/home/qzf7nj/nerf/wriva_work/scripts"
TAG="${SLURM_JOB_ID:-local}"

NERF_PACK="/scratch/${USER}/wriva/wriva_work_exports/t02_v01_s00_input_75pct"
CONFIG_NERF="${CONFIG_NERF:-${NERF_PACK}/outputs_ds4_i30k/unnamed/nerfacto/2026-04-11_093405/config.yml}"
SCENE_100="/scratch/${USER}/wriva/vggt_bundles/100pct"
SCENE_75="/scratch/${USER}/wriva/vggt_bundles/75pct"
OUTPUT_SUBDIR="${OUTPUT_SUBDIR:-gs_outputs_colmap_v2}"
CONFIG_100="${CONFIG_100:-${SCENE_100}/${OUTPUT_SUBDIR}/unnamed/splatfacto/2026-04-08_172038/config.yml}"
CONFIG_75="${CONFIG_75:-${SCENE_75}/${OUTPUT_SUBDIR}/unnamed/splatfacto/2026-04-08_172919/config.yml}"

OUT_ROOT="/scratch/${USER}/wriva/wriva_work_exports/paper_worst_stills_${TAG}"
mkdir -p "${OUT_ROOT}"

echo "=== Job ${SLURM_JOB_ID:-local} host=$(hostname) date=$(date -Is) ==="
echo "OUT_ROOT=${OUT_ROOT} TOP_K=${TOP_K}"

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

JSON_N="${OUT_ROOT}/nerf_ds4_i30k_${TAG}.json"
CSV_N="${OUT_ROOT}/nerf_ds4_i30k_${TAG}.csv"
REN_N="${OUT_ROOT}/renders_nerf_ds4_i30k"

JSON_100="${OUT_ROOT}/splatfacto_100pct_${TAG}.json"
CSV_100="${OUT_ROOT}/splatfacto_100pct_${TAG}.csv"
REN_100="${OUT_ROOT}/renders_splatfacto_100pct"

JSON_75="${OUT_ROOT}/splatfacto_75pct_${TAG}.json"
CSV_75="${OUT_ROOT}/splatfacto_75pct_${TAG}.csv"
REN_75="${OUT_ROOT}/renders_splatfacto_75pct"

echo "--- NeRF 75% ds4 i30k ---"
cd "${NERF_PACK}"
python "${SCRIPT_DIR}/run_nerf_metrics.py" \
  --load-config "${CONFIG_NERF}" \
  --output-json "${JSON_N}" \
  --output-csv "${CSV_N}" \
  --split "${SPLIT}" \
  --top-k "${TOP_K}" \
  --render-dir "${REN_N}"

echo "--- splatfacto 100% ---"
cd "${SCENE_100}"
python "${SCRIPT_DIR}/run_nerf_metrics.py" \
  --load-config "${CONFIG_100}" \
  --output-json "${JSON_100}" \
  --output-csv "${CSV_100}" \
  --split "${SPLIT}" \
  --top-k "${TOP_K}" \
  --render-dir "${REN_100}"

echo "--- splatfacto 75% ---"
cd "${SCENE_75}"
python "${SCRIPT_DIR}/run_nerf_metrics.py" \
  --load-config "${CONFIG_75}" \
  --output-json "${JSON_75}" \
  --output-csv "${CSV_75}" \
  --split "${SPLIT}" \
  --top-k "${TOP_K}" \
  --render-dir "${REN_75}"

echo "=== Done ==="
echo "Root: ${OUT_ROOT}"
