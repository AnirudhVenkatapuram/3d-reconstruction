#!/bin/bash
#SBATCH --account=ml_at_uva
#SBATCH --partition=standard
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G
#SBATCH --time=00:10:00
#SBATCH --job-name=b4_batch_audit_receipt
set -euo pipefail
cd /sfs/gpfs/tardis/home/qzf7nj/nerf/local_artifacts/fsgr_research/20261106_fsgr_benefit_harm_v1/b4_scene_prefix_preparation_20261107_v2
sha256sum -c COLLECT_BATCH_LOCK.sha256
exec /home/qzf7nj/.conda/envs/ns2/bin/python collect_batches.py
