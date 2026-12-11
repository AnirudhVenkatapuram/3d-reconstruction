#!/bin/bash
#SBATCH --job-name=b1_source_inv
#SBATCH --account=ml_at_uva
#SBATCH --partition=standard
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=00:20:00
#SBATCH --output=local_artifacts/fsgr_research/20261106_fsgr_benefit_harm_v1/b1_master_20261107_v2/source_inventory_%j.out
set -euo pipefail
cd /sfs/gpfs/tardis/home/qzf7nj/nerf
echo '24d5f34c19b337a482a45fc2b17c1bf8727c28094ab82f19b52d1403115ab59f  local_artifacts/fsgr_research/20261106_fsgr_benefit_harm_v1/b1_master_20261107_v2/source_inventory.py' | sha256sum -c -
/home/qzf7nj/.conda/envs/ns2/bin/python local_artifacts/fsgr_research/20261106_fsgr_benefit_harm_v1/b1_master_20261107_v2/source_inventory.py local_artifacts/fsgr_research/20261106_fsgr_benefit_harm_v1/b1_master_20261107_v2/SOURCE_INVENTORY.json
