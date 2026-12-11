#!/bin/bash
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --constraint=a6000
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=08:00:00
#SBATCH --job-name=paper1_v2
#SBATCH --output=slurm_logs/%x_%j.out
#SBATCH --error=slurm_logs/%x_%j.err
set -euo pipefail
: "${NERF_ROOT:?Set repository root}"
: "${PACK:?Set canonical calibration pack}"
: "${OUTPUT:?Set unique output path}"
: "${RENDERER:?nerfacto or splatfacto}"
: "${TRACK:?reconstruction or heldout}"
: "${POSE_SOURCE:?wriva, colmap or vggt}"
source "${NERF_ROOT}/wriva_work/scripts/slurm_common.sh"
slurm_activate_conda ns2
module load gcc/11.4.0
module load cuda/12.8.0
export PYTHONNOUSERSITE=1
cd "${NERF_ROOT}"
python wriva_work/scripts/paper1_v2_run.py --pack "${PACK}" --output "${OUTPUT}" \
    --renderer "${RENDERER}" --track "${TRACK}" --pose-source "${POSE_SOURCE}" \
    --seed "${SEED:-42}" --iterations "${ITERATIONS:-30000}" --execute
