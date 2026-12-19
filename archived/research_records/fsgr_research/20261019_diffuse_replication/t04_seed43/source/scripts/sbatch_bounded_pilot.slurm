#!/bin/bash
#SBATCH --account=ml_at_uva
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --constraint=a6000
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=01:30:00
#SBATCH --job-name=bounded_pilot
set -euo pipefail
: "${RESEARCH_RUN:?}"
: "${RESEARCH_STAGE:?}"
source "${RESEARCH_RUN}/source/scripts/slurm_common.sh"
slurm_activate_conda ns2
module load gcc/11.4.0
module load cuda/12.8.0
export CUDA_HOME="$(dirname "$(dirname "$(command -v nvcc)")")"
export PYTHONNOUSERSITE=1
export PYTHONPATH="${RESEARCH_RUN}/source/python"
export TORCH_CUDA_ARCH_LIST=8.6
export TORCH_EXTENSIONS_DIR=/home/qzf7nj/nerf/local_artifacts/fsgr_reruns/20261017_corrected_cuda128/torch_extensions
export MAX_JOBS=4
export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4
export HF_HUB_OFFLINE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
exec "${HOME}/.conda/envs/ns2/bin/python" -u "${RESEARCH_RUN}/source/scripts/replication_baseline.py" \
  --run-dir "${RESEARCH_RUN}" --stage "${RESEARCH_STAGE}" --variant "${RESEARCH_VARIANT:-}"
