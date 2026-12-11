#!/bin/bash
#SBATCH --job-name=b1_guide_ids
#SBATCH --account=ml_at_uva
#SBATCH --partition=standard
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=00:20:00
#SBATCH --output=local_artifacts/fsgr_research/20261106_fsgr_benefit_harm_v1/b1_master_20261107_v2/guide_audit_%j.out
set -euo pipefail
cd /sfs/gpfs/tardis/home/qzf7nj/nerf
echo 'ef5733f30666add53c818ea60b444634c5b85b520df7e5ee5c111f8541abfdc7  local_artifacts/fsgr_research/20261106_fsgr_benefit_harm_v1/b1_derived_guide_audit_20261107/audit.py' | sha256sum -c -
/home/qzf7nj/.conda/envs/ns2/bin/python local_artifacts/fsgr_research/20261106_fsgr_benefit_harm_v1/b1_derived_guide_audit_20261107/audit.py local_artifacts/fsgr_research/20261106_fsgr_benefit_harm_v1/b1_master_20261107_v2/GUIDE_AUDIT_RESULT.json
