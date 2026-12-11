#!/bin/bash
#SBATCH --job-name=b1-discovery-data-v2
#SBATCH --account=ml_at_uva
#SBATCH --partition=standard
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=00:20:00
#SBATCH --output=/sfs/gpfs/tardis/home/qzf7nj/nerf/local_artifacts/fsgr_research/20261106_fsgr_benefit_harm_v1/b1_discovery_data_audit_20261107_v2/slurm_%j.out
#SBATCH --error=/sfs/gpfs/tardis/home/qzf7nj/nerf/local_artifacts/fsgr_research/20261106_fsgr_benefit_harm_v1/b1_discovery_data_audit_20261107_v2/slurm_%j.err
set -euo pipefail
cd /sfs/gpfs/tardis/home/qzf7nj/nerf/local_artifacts/fsgr_research/20261106_fsgr_benefit_harm_v1/b1_discovery_data_audit_20261107_v2
sha256sum -c LOCK.sha256
: "${SLURM_JOB_ID:?must run under Slurm}"
/home/qzf7nj/.conda/envs/ns2/bin/python audit.py SPEC_DRAFT.json "RESULT_${SLURM_JOB_ID}.json"
