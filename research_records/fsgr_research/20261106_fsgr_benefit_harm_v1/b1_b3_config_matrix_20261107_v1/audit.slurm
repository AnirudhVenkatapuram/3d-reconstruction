#!/bin/bash
#SBATCH --job-name=b1-b3-config-40
#SBATCH --account=ml_at_uva
#SBATCH --partition=standard
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=01:00:00
#SBATCH --output=/sfs/gpfs/tardis/home/qzf7nj/nerf/local_artifacts/fsgr_research/20261106_fsgr_benefit_harm_v1/b1_b3_config_matrix_20261107_v1/slurm_%j.out
#SBATCH --error=/sfs/gpfs/tardis/home/qzf7nj/nerf/local_artifacts/fsgr_research/20261106_fsgr_benefit_harm_v1/b1_b3_config_matrix_20261107_v1/slurm_%j.err
set -euo pipefail
export CUDA_VISIBLE_DEVICES=''
cd /sfs/gpfs/tardis/home/qzf7nj/nerf/local_artifacts/fsgr_research/20261106_fsgr_benefit_harm_v1/b1_b3_config_matrix_20261107_v1
sha256sum -c LOCK.sha256
: "${SLURM_JOB_ID:?must run under Slurm}"
/home/qzf7nj/.conda/envs/ns2/bin/python matrix.py SPEC.json "RESULT_${SLURM_JOB_ID}.json"
