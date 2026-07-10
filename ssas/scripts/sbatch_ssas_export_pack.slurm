#!/bin/bash
#SBATCH -A spinquest_standard
#SBATCH -p standard
#SBATCH -c 2
#SBATCH -t 1:00:00
#SBATCH -J ssas_export
#SBATCH -o slurm_logs/%x_%j.out
#SBATCH -e slurm_logs/%x_%j.err
set -euo pipefail
: "${USER:=$(whoami)}"
SCENE="${SCENE:?}"
PACK="${PACK:?}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
# shellcheck source=../env/scratch_paths.sh
source "${SCRIPT_DIR}/env/scratch_paths.sh"
NERF_ROOT="${NERF_ROOT}"
CONDA_ENV="${CONDA_ENV:-ssas-pre}"
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "${CONDA_ENV}"
python "${NERF_ROOT}/github/jhapl-nerf/scripts/wriva/export_nerfstudio.py" "${SCENE}" -o "${PACK}" --mode input
ssas-build-splits --pack "${PACK}" --profile "${SPLIT_PROFILE:-cross_altitude}" --scene "${SCENE}"
python "${NERF_ROOT}/wriva_work/scripts/patch_locked_pack_split_filenames.py" "${PACK}"
