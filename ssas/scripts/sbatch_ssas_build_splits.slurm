#!/bin/bash
#SBATCH -A spinquest_standard
#SBATCH -p standard
#SBATCH -c 2
#SBATCH -t 0:30:00
#SBATCH -J ssas_splits
#SBATCH -o slurm_logs/%x_%j.out
#SBATCH -e slurm_logs/%x_%j.err
set -euo pipefail
PACK="${PACK:?}"
SCENE="${SCENE:-}"
PROFILE="${SPLIT_PROFILE:-cross_altitude}"
CONDA_ENV="${CONDA_ENV:-ssas-pre}"
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "${CONDA_ENV}"
EXTRA=()
[[ -n "${SCENE}" ]] && EXTRA=(--scene "${SCENE}")
ssas-build-splits --pack "${PACK}" --profile "${PROFILE}" "${EXTRA[@]}"
python "${NERF_ROOT:-${REPO_ROOT:-$HOME/nerf}}/wriva_work/scripts/patch_locked_pack_split_filenames.py" "${PACK}"
