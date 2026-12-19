#!/bin/bash
#SBATCH --account=ml_at_uva
#SBATCH --partition=standard
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=01:00:00
#SBATCH --job-name=b2_full_config_audit
set -euo pipefail
cd /sfs/gpfs/tardis/home/qzf7nj/nerf/local_artifacts/fsgr_research/20261106_fsgr_benefit_harm_v1/b1_b2_full_config_audit_20261107_v1
sha256sum -c LOCK.sha256
export CUDA_VISIBLE_DEVICES=''
exec /home/qzf7nj/.conda/envs/ns2/bin/python matrix.py SPEC.json
