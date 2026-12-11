#!/bin/bash
#SBATCH -A spinquest_standard
#SBATCH -p gpu
#SBATCH --gres=gpu:1
#SBATCH -c 4
#SBATCH -t 5:00:00
#SBATCH -J wriva_nerf_train_flythrough
#SBATCH -o slurm_logs/%x_%j.out
#SBATCH -e slurm_logs/%x_%j.err
#SBATCH --mem=64G
#
# One job: Nerfacto training (conda nerfstudio) + line flythrough MP4.
# Edit #SBATCH lines and the CONFIGURATION block below, then:
#   sbatch /path/to/sbatch_train_and_flythrough.slurm
#
# Optional: values you export before sbatch override the defaults in this file.

set -euo pipefail

# =============================================================================
# CONFIGURATION — set your paths here (defaults use $USER for /scratch)
# =============================================================================
: "${USER:=$(whoami)}"

# Nerfstudio pack: directory that contains transforms.json and images/
NERF_PACK=/scratch/qzf7nj/wriva/wriva_work_exports/t02_v01_s00_input_75pct

# Training length
MAX_ITER="${MAX_ITER:-30000}"

# Conda env name
CONDA_ENV="${CONDA_ENV:-ns2}"

# If empty, script tries to find conda (see below). Set explicitly if needed:
# CONDA_BASE="/path/to/miniforge3"
CONDA_BASE="${CONDA_BASE:-}"

# Avoid ~/.local polluting the job environment
PYTHONNOUSERSITE="${PYTHONNOUSERSITE:-1}"

# Flythrough line (see render_flythrough_line.sh)
START_I="${START_I:-0}"
END_I="${END_I:--1}"
STEPS="${STEPS:-120}"
FLY_SECONDS="${FLY_SECONDS:-6}"
# OUT_MP4 left unset here → default includes SLURM_JOB_ID after we know it

# =============================================================================

echo "=== Job ${SLURM_JOB_ID:-local} host=$(hostname) date=$(date -Is) ==="
echo "NERF_PACK=${NERF_PACK} MAX_ITER=${MAX_ITER}"

if [[ ! -f "${NERF_PACK}/transforms.json" ]]; then
  echo "Missing ${NERF_PACK}/transforms.json — fix NERF_PACK in this script." >&2
  exit 1
fi

if [[ -z "${CONDA_BASE}" ]]; then
  if command -v conda >/dev/null 2>&1; then
    CONDA_BASE="$(conda info --base)"
  elif [[ -f "${HOME}/miniforge3/etc/profile.d/conda.sh" ]]; then
    CONDA_BASE="${HOME}/miniforge3"
  elif [[ -f "${HOME}/.conda/etc/profile.d/conda.sh" ]]; then
    CONDA_BASE="${HOME}/.conda"
  elif [[ -f "/sfs/weka/applications/202506_build/software/standard/core/miniforge/24.3.0-py3.11/etc/profile.d/conda.sh" ]]; then
    CONDA_BASE="/sfs/weka/applications/202506_build/software/standard/core/miniforge/24.3.0-py3.11"
  else
    echo "CONDA_BASE not set and conda not found. Set CONDA_BASE in this script's CONFIGURATION block." >&2
    exit 1
  fi
fi

# shellcheck source=/dev/null
source "${CONDA_BASE}/etc/profile.d/conda.sh"
conda activate "${CONDA_ENV}"
echo "conda: ${CONDA_BASE} env=${CONDA_ENV}"
export PYTHONNOUSERSITE

export MAX_ITER
export NERF_PACK
export START_I END_I STEPS FLY_SECONDS
cd "${NERF_PACK}"

echo "Training in ${NERF_PACK} MAX_ITER=${MAX_ITER}"
ns-train nerfacto \
  --max-num-iterations "${MAX_ITER}" \
  --pipeline.model.enable-collider False \
  --viewer.quit-on-train-completion True \
  nerfstudio-data --data .

CONFIG="$(find "${NERF_PACK}/outputs" -name config.yml 2>/dev/null | sort | tail -1)"
if [[ -z "${CONFIG}" || ! -f "${CONFIG}" ]]; then
  echo "No config.yml under ${NERF_PACK}/outputs — cannot render flythrough." >&2
  exit 2
fi
export CONFIG
echo "Using config: ${CONFIG}"

SCRIPT_DIR="${SCRIPT_DIR:-/home/qzf7nj/nerf/wriva_work/scripts}"
export OUT_MP4="${OUT_MP4:-${NERF_PACK}/renders/flythrough_line_${SLURM_JOB_ID:-manual}.mp4}"
mkdir -p "$(dirname "${OUT_MP4}")"

bash "${SCRIPT_DIR}/render_flythrough_line.sh"

echo "Done. MP4: ${OUT_MP4}"
