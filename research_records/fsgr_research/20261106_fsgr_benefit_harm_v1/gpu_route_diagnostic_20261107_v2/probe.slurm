#!/bin/bash -l
#SBATCH --job-name=b2_route_gpu_recovery
#SBATCH --account=ml_at_uva
#SBATCH --partition=gpu
#SBATCH --constraint=a6000
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=00:20:00
#SBATCH --output=/sfs/gpfs/tardis/home/qzf7nj/nerf/local_artifacts/fsgr_research/20261106_fsgr_benefit_harm_v1/gpu_route_diagnostic_20261107_v2/slurm_%j.out
#SBATCH --error=/sfs/gpfs/tardis/home/qzf7nj/nerf/local_artifacts/fsgr_research/20261106_fsgr_benefit_harm_v1/gpu_route_diagnostic_20261107_v2/slurm_%j.err
set -euo pipefail
cd /sfs/gpfs/tardis/home/qzf7nj/nerf/local_artifacts/fsgr_research/20261106_fsgr_benefit_harm_v1/gpu_route_diagnostic_20261107_v2
sha256sum -c SOURCE.sha256
module load gcc/11.4.0
module load cuda/12.8.0
export PATH="/home/qzf7nj/.conda/envs/ns2/bin:$PATH"
command -v ninja
ninja --version
command -v nvcc
export CUDA_HOME="$(dirname "$(dirname "$(command -v nvcc)")")"
export TORCH_CUDA_ARCH_LIST=8.6
export MAX_JOBS=2
export OMP_NUM_THREADS=2
export HF_HUB_OFFLINE=1
export TORCH_EXTENSIONS_DIR="/scratch/qzf7nj/wriva/fsgr_research/gpu_route_diagnostic_20261107_v2/torch_extensions"
echo '87ecf5668483a7c9b4151abcd2d529ea496589c2d3728a80e4b8fe19d0c89557  /scratch/qzf7nj/wriva/fsgr_research/gpu_route_diagnostic_20261107_v2/torch_extensions/gsplat_cuda/gsplat_cuda.so' | sha256sum -c -
nvidia-smi --query-gpu=name,driver_version --format=csv,noheader
/home/qzf7nj/.conda/envs/ns2/bin/python probe.py "RESULT_${SLURM_JOB_ID}.json"
