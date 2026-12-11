#!/bin/bash
#SBATCH --account=ml_at_uva
#SBATCH --partition=standard
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=00:30:00
#SBATCH --job-name=b4_prefix_receipt
set -euo pipefail
cd /sfs/gpfs/tardis/home/qzf7nj/nerf/local_artifacts/fsgr_research/20261106_fsgr_benefit_harm_v1/b4_native_prefix_execution_20261107_v1
sha256sum -c COLLECTOR_LOCK.sha256
exec /home/qzf7nj/.conda/envs/ns2/bin/python collect_prefixes.py
