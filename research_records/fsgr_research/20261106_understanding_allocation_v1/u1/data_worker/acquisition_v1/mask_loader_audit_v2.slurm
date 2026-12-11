#!/bin/bash
#SBATCH --job-name=u1_mask_loader_audit_v2
#SBATCH --account=ml_at_uva
#SBATCH --partition=standard
#SBATCH --time=00:30:00
#SBATCH --cpus-per-task=1
#SBATCH --mem=12G
#SBATCH --output=/sfs/gpfs/tardis/home/qzf7nj/nerf/local_artifacts/fsgr_research/20261106_understanding_allocation_v1/u1/data_worker/acquisition_v1/mask-loader-v2-%j.out
#SBATCH --error=/sfs/gpfs/tardis/home/qzf7nj/nerf/local_artifacts/fsgr_research/20261106_understanding_allocation_v1/u1/data_worker/acquisition_v1/mask-loader-v2-%j.err
set -euo pipefail
/home/qzf7nj/.conda/envs/ns2/bin/python /sfs/gpfs/tardis/home/qzf7nj/nerf/local_artifacts/fsgr_research/20261106_understanding_allocation_v1/u1/data_worker/acquisition_v1/mask_loader_audit_v2.py
