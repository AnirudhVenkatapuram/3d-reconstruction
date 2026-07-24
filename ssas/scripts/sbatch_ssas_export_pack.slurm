#!/bin/bash
#SBATCH -c 2
#SBATCH -t 1:00:00
#SBATCH -J ssas_export
#SBATCH -o slurm_logs/%x_%j.out
#SBATCH -e slurm_logs/%x_%j.err
set -euo pipefail
SCENE="${SCENE:?}"
PACK="${PACK:?}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
REPO_ROOT="${REPO_ROOT:-$(cd "${SCRIPT_DIR}/.." && pwd)}"
CONDA_ENV="${CONDA_ENV:-ssas-pre}"
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "${CONDA_ENV}"
python "${REPO_ROOT}/scripts/wriva/export_nerfstudio.py" "${SCENE}" -o "${PACK}" --mode input
ssas-build-splits --pack "${PACK}" --profile "${SPLIT_PROFILE:-cross_altitude}" --scene "${SCENE}"
python "${REPO_ROOT}/wriva_work/scripts/patch_locked_pack_split_filenames.py" "${PACK}"
