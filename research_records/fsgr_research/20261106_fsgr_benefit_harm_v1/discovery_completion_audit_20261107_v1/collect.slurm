#!/bin/bash
#SBATCH --account=ml_at_uva
#SBATCH --partition=standard
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=04:00:00
#SBATCH --job-name=core44_terminal_audit
set -euo pipefail
cd /sfs/gpfs/tardis/home/qzf7nj/nerf/local_artifacts/fsgr_research/20261106_fsgr_benefit_harm_v1/discovery_completion_audit_20261107_v1
sha256sum -c LOCK.sha256
export CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1
/home/qzf7nj/.conda/envs/ns2/bin/python test_collect.py
exec /home/qzf7nj/.conda/envs/ns2/bin/python collect.py
