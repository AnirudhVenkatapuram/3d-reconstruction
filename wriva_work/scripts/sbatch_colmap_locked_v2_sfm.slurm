#!/bin/bash
#SBATCH -A spinquest_standard
#SBATCH -p standard
#SBATCH -c 8
#SBATCH -t 4:00:00
#SBATCH -J colmap_locked
#SBATCH -o slurm_logs/%x_%j.out
#SBATCH -e slurm_logs/%x_%j.err
#SBATCH --mem=64G
#
# Train-only COLMAP SfM + val/test registration on a locked WRIVA pack.
# Exports nerfstudio-data layout under <PACK>/pose_exports/colmap_<LABEL>/.
#
#   PACK=/scratch/$USER/wriva/wriva_work_exports/t02_v01_s00_input_locked_v2_100 \
#   LABEL=100pct sbatch sbatch_colmap_locked_v2_sfm.slurm
#
set -euo pipefail

: "${USER:=$(whoami)}"
PACK="${PACK:-/scratch/${USER}/wriva/wriva_work_exports/t02_v01_s00_input_locked_v2_100}"
LABEL="${LABEL:-100pct}"
CONDA_ENV="${CONDA_ENV:-ns2}"
CONDA_BASE="${CONDA_BASE:-}"
PYTHONNOUSERSITE="${PYTHONNOUSERSITE:-1}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=slurm_common.sh
source "${SCRIPT_DIR}/slurm_common.sh"

SFM_OUT="${PACK}/colmap_sfm_locked"
POSE_EXPORT="${PACK}/pose_exports/colmap_${LABEL}"

echo "=== Job ${SLURM_JOB_ID:-local} host=$(hostname) date=$(date -Is) ==="
echo "PACK=${PACK} SFM_OUT=${SFM_OUT} POSE_EXPORT=${POSE_EXPORT}"

slurm_activate_conda "${CONDA_ENV:-ns2}"
module load gcc/11.4.0 2>/dev/null || true

python "${SCRIPT_DIR}/run_colmap_train_only_register.py" \
  --pack "${PACK}" \
  --output "${SFM_OUT}" \
  --num-threads 4 \
  --max-image-size 1200 \
  --skip-train-if-sparse

python "${SCRIPT_DIR}/colmap_sparse_to_transforms.py" \
  --pack "${PACK}" \
  --sparse "${SFM_OUT}/sparse/0" \
  --output "${POSE_EXPORT}"

echo "=== COLMAP pose export ready: ${POSE_EXPORT}/transforms.json ==="
