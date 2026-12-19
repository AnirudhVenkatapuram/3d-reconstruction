#!/bin/bash
#SBATCH --account=ml_at_uva
#SBATCH --partition=standard
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --array=0-5%2
#SBATCH --job-name=b4_loader_cpu_batch_v2
set -euo pipefail
cd /sfs/gpfs/tardis/home/qzf7nj/nerf/local_artifacts/fsgr_research/20261106_fsgr_benefit_harm_v1/b4_scene_prefix_preparation_20261107_v2
sha256sum -c BATCH_V2_LOCK.sha256
export CUDA_VISIBLE_DEVICES='' PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4
exec /home/qzf7nj/.conda/envs/ns2/bin/python batch_probe_v2.py --index "$SLURM_ARRAY_TASK_ID"
