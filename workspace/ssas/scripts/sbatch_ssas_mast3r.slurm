#!/bin/bash
#SBATCH -A spinquest_standard
#SBATCH -p gpu
#SBATCH --gres=gpu:1
#SBATCH -c 4
#SBATCH -t 4:00:00
#SBATCH -J ssas_mast3r
#SBATCH -o slurm_logs/%x_%j.out
#SBATCH -e slurm_logs/%x_%j.err
#SBATCH --mem=64G
set -euo pipefail
PACK="${PACK:?}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
# shellcheck source=../env/scratch_paths.sh
source "${SCRIPT_DIR}/env/scratch_paths.sh"
CONDA_ENV="${CONDA_ENV:-mast3r}"
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "${CONDA_ENV}"
module load gcc/11.4.0 2>/dev/null || true
module load cuda/12.4.1 2>/dev/null || true
export PYTHONNOUSERSITE=1
export MAST3R_SRC="${MAST3R_SRC:-/scratch/${USER}/src/mast3r}"
ssas-run-mast3r --pack "${PACK}" --pairs "${PACK}/pair_graph.json" --out "${PACK}/mast3r_pairs"
conda activate ssas-pre
ssas-fuse-geometry --pairs-dir "${PACK}/mast3r_pairs" --pack "${PACK}" --out "${PACK}/scene_geometry.json"
ssas-export-geometry --geometry "${PACK}/scene_geometry.json" --pack "${PACK}"
