#!/bin/bash
#SBATCH --account=ml_at_uva
#SBATCH --partition=gpu
#SBATCH --constraint=a6000
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=00:45:00
#SBATCH --job-name=core44_worker_aligned_step
set -euo pipefail
cd /sfs/gpfs/tardis/home/qzf7nj/nerf/local_artifacts/fsgr_research/20261106_fsgr_benefit_harm_v1/user_override_20261107_v1/discovery_core44_v1/merged_candidate_v1
sha256sum -c ALIGNED_LOCK.sha256
(cd .. && sha256sum -c SOURCE_LOCK.sha256)
(cd ../.. && sha256sum -c controls_v2_historical_map/SOURCE_SHA256.txt && cd checkpoint_teacher_exclusion_v1 && sha256sum -c ALIGNED_LOCK.sha256)
module load gcc/11.4.0
module load cuda/12.8.0
export PATH=/home/qzf7nj/.conda/envs/ns2/bin:"${PATH}"
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 MAX_JOBS=4 HF_HUB_OFFLINE=1
export TORCH_CUDA_ARCH_LIST='8.0;8.6'
export TORCH_EXTENSIONS_DIR=/scratch/qzf7nj/wriva/paper1_v2/torch_extensions_cuda128
/home/qzf7nj/.conda/envs/ns2/bin/python worker.py --stage train --index 7 --smoke
exec /home/qzf7nj/.conda/envs/ns2/bin/python worker.py --stage eval --index 7 --smoke
