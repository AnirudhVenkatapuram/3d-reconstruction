#!/bin/bash
#SBATCH --account=ml_at_uva
#SBATCH --partition=standard
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G
#SBATCH --time=00:15:00
#SBATCH --job-name=b1_setup_identity_receipt
set -euo pipefail
cd /sfs/gpfs/tardis/home/qzf7nj/nerf/local_artifacts/fsgr_research/20261106_fsgr_benefit_harm_v1/user_override_20261107_v1
sha256sum -c MATRIX_COLLECT_V2_LOCK.sha256
/home/qzf7nj/.conda/envs/ns2/bin/python matrix_collect.py
