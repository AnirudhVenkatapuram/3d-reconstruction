#!/bin/bash
# CPU-only audit; this file does not submit itself.
#SBATCH --account=ml_at_uva
#SBATCH --partition=standard
#SBATCH --job-name=b1-cpu-env
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G
#SBATCH --time=00:05:00
#SBATCH --output=/sfs/gpfs/tardis/home/qzf7nj/nerf/local_artifacts/fsgr_research/20261106_fsgr_benefit_harm_v1/b1_cpu_slurm_environment_audit_20261107_v1/slurm-%j.out
#SBATCH --error=/sfs/gpfs/tardis/home/qzf7nj/nerf/local_artifacts/fsgr_research/20261106_fsgr_benefit_harm_v1/b1_cpu_slurm_environment_audit_20261107_v1/slurm-%j.err

set -euo pipefail
export CUDA_VISIBLE_DEVICES=''
exec /home/qzf7nj/.conda/envs/ns2/bin/python /sfs/gpfs/tardis/home/qzf7nj/nerf/local_artifacts/fsgr_research/20261106_fsgr_benefit_harm_v1/b1_cpu_slurm_environment_audit_20261107_v1/audit_cpu.py --output-root /sfs/gpfs/tardis/home/qzf7nj/nerf/local_artifacts/fsgr_research/20261106_fsgr_benefit_harm_v1/b1_cpu_slurm_environment_audit_20261107_v1
