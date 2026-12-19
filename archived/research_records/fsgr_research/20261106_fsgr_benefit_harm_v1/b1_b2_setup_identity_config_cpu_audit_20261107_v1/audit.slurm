#!/bin/bash
#SBATCH --account=ml_at_uva
#SBATCH --partition=standard
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=02:00:00
#SBATCH --job-name=b2_reconciled_lock_cpu
set -euo pipefail
cd /sfs/gpfs/tardis/home/qzf7nj/nerf/local_artifacts/fsgr_research/20261106_fsgr_benefit_harm_v1/b1_b2_setup_identity_config_cpu_audit_20261107_v1
sha256sum -c LOCK.sha256
sha256sum -c SOURCE_PINS.sha256
( cd ../b2_v7_pure_setup_identity_repair_20261107_v2 && sha256sum -c SOURCE_FILES.sha256 && sha256sum -c LOCK_RECONCILIATION.sha256 )
export CUDA_VISIBLE_DEVICES=''
/home/qzf7nj/.conda/envs/ns2/bin/python -m unittest -v test_audit test_private_import
exec /home/qzf7nj/.conda/envs/ns2/bin/python matrix.py
