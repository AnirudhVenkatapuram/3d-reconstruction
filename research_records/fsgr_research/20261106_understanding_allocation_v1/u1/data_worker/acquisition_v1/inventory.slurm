#!/bin/bash
#SBATCH --job-name=u1_data_inventory
#SBATCH --account=ml_at_uva
#SBATCH --partition=standard
#SBATCH --time=01:00:00
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --output=/sfs/gpfs/tardis/home/qzf7nj/nerf/local_artifacts/fsgr_research/20261106_understanding_allocation_v1/u1/data_worker/acquisition_v1/inventory-%j.out
#SBATCH --error=/sfs/gpfs/tardis/home/qzf7nj/nerf/local_artifacts/fsgr_research/20261106_understanding_allocation_v1/u1/data_worker/acquisition_v1/inventory-%j.err
set -euo pipefail
python /sfs/gpfs/tardis/home/qzf7nj/nerf/local_artifacts/fsgr_research/20261106_understanding_allocation_v1/u1/data_worker/acquisition_v1/inventory.py
