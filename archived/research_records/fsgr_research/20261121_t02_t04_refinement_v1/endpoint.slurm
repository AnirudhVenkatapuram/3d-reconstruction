#!/bin/bash
#SBATCH --account=ml_at_uva
#SBATCH --partition=gpu
#SBATCH --constraint=a6000
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
set -euo pipefail
cd /sfs/gpfs/tardis/home/qzf7nj/nerf/local_artifacts/fsgr_research/20261121_t02_t04_refinement_v1
module load gcc/11.4.0
module load cuda/12.8.0
export PATH=/home/qzf7nj/.conda/envs/ns2/bin:"${PATH}"
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 MAX_JOBS=4 HF_HUB_OFFLINE=1
export TORCH_CUDA_ARCH_LIST='8.0;8.6'
export TORCH_EXTENSIONS_DIR=/scratch/qzf7nj/wriva/paper1_v2/torch_extensions_cuda128
/home/qzf7nj/.conda/envs/ns2/bin/python run.py --stage train --index "$SLURM_ARRAY_TASK_ID"
/home/qzf7nj/.conda/envs/ns2/bin/python run.py --stage eval --index "$SLURM_ARRAY_TASK_ID"
TASK_NAME=$(/home/qzf7nj/.conda/envs/ns2/bin/python -c 'import json,os;print(json.load(open("SPEC.json"))["rows"][int(os.environ["SLURM_ARRAY_TASK_ID"])]["task_id"])')
exec /scratch/qzf7nj/conda/envs/fsgr_dreamsim_recovery/bin/python score_regions.py "/scratch/qzf7nj/wriva/fsgr_research/20261121_t02_t04_refinement_v1/fits/${TASK_NAME}/evaluation"
