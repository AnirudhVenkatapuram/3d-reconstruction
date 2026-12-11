#!/bin/bash
#SBATCH --job-name=slurm_smoke_test
#SBATCH --account=ml_at_uva
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=256M
#SBATCH --time=00:01:00
#SBATCH --output=slurm_smoke_test-%j.out

set -euo pipefail
printf 'Slurm smoke test started at %s\n' "$(date -Is)"
printf 'Job ID: %s\n' "${SLURM_JOB_ID:-unknown}"
printf 'Compute node: %s\n' "$(hostname)"
sleep 5
printf 'Slurm smoke test finished at %s\n' "$(date -Is)"
