#!/bin/bash
#SBATCH --job-name=u1_scheduler_check
#SBATCH --account=ml_at_uva
#SBATCH --partition=standard
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=1G
#SBATCH --time=00:02:00
#SBATCH --output=/sfs/gpfs/tardis/home/qzf7nj/nerf/local_artifacts/fsgr_research/20261106_understanding_allocation_v1/u1/scheduler_recheck_20261106/slurm-%j.out
set -eu
printf 'job_id=%s\npartition=%s\naccount=%s\nhost=%s\n' "$SLURM_JOB_ID" "$SLURM_JOB_PARTITION" "$SLURM_JOB_ACCOUNT" "$(hostname)"
date -u '+utc=%Y-%m-%dT%H:%M:%SZ'
