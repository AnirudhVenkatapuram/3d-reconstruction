#!/bin/bash
#SBATCH --job-name=b1_setup_suites
#SBATCH --account=ml_at_uva
#SBATCH --partition=standard
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=00:15:00
#SBATCH --output=/sfs/gpfs/tardis/home/qzf7nj/nerf/local_artifacts/fsgr_research/20261106_fsgr_benefit_harm_v1/b1_setup_calibration_cpu_audit_20261107_v2/slurm_%j.out
set -euo pipefail
export CUDA_VISIBLE_DEVICES=''
export PYTHONDONTWRITEBYTECODE=1
cd /sfs/gpfs/tardis/home/qzf7nj/nerf/local_artifacts/fsgr_research/20261106_fsgr_benefit_harm_v1/b1_setup_calibration_cpu_audit_20261107_v2
sha256sum -c PACKAGE_LOCK.sha256
/home/qzf7nj/.conda/envs/ns2/bin/python run_suites.py
