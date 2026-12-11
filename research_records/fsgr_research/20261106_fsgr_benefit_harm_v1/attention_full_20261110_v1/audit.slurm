#!/bin/bash
#SBATCH --account=ml_at_uva
#SBATCH --partition=standard
#SBATCH --cpus-per-task=2
#SBATCH --mem=12G
#SBATCH --time=04:00:00
#SBATCH --job-name=attention_quality_audit
set -euo pipefail
cd /sfs/gpfs/tardis/home/qzf7nj/nerf/local_artifacts/fsgr_research/20261106_fsgr_benefit_harm_v1/attention_full_20261110_v1
export CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1
exec /home/qzf7nj/.conda/envs/ns2/bin/python audit.py
