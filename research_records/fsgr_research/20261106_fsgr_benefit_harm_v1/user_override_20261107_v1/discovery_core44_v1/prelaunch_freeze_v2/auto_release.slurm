#!/bin/bash
#SBATCH --account=ml_at_uva
#SBATCH --partition=standard
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=00:20:00
#SBATCH --job-name=core44_auto_release
set -euo pipefail
cd /sfs/gpfs/tardis/home/qzf7nj/nerf/local_artifacts/fsgr_research/20261106_fsgr_benefit_harm_v1/user_override_20261107_v1/discovery_core44_v1/prelaunch_freeze_v2
sha256sum -c AUTO_LOCK.sha256
exec /home/qzf7nj/.conda/envs/ns2/bin/python auto_release.py
