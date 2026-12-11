#!/bin/bash
#SBATCH --job-name=b1_metric_hash
#SBATCH --account=ml_at_uva
#SBATCH --partition=standard
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G
#SBATCH --time=00:15:00
#SBATCH --output=local_artifacts/fsgr_research/20261106_fsgr_benefit_harm_v1/b1_master_20261107_v2/metric_weight_inventory_%j.out
set -euo pipefail
cd /sfs/gpfs/tardis/home/qzf7nj/nerf
echo 'd934904caa89480ceaa026cba3057b2d3759112d5a1458aba192b76fa2167dc4  local_artifacts/fsgr_research/20261106_fsgr_benefit_harm_v1/b1_master_20261107_v2/metric_weight_inventory.py' | sha256sum -c -
/home/qzf7nj/.conda/envs/ns2/bin/python local_artifacts/fsgr_research/20261106_fsgr_benefit_harm_v1/b1_master_20261107_v2/metric_weight_inventory.py local_artifacts/fsgr_research/20261106_fsgr_benefit_harm_v1/b1_master_20261107_v2/METRIC_WEIGHT_INVENTORY.json
