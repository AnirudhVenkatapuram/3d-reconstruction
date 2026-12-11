#!/bin/bash
# Prepared CPU-only binding byte audit; this script does not submit itself.
#SBATCH --account=ml_at_uva
#SBATCH --partition=standard
#SBATCH --job-name=b1-binding-hash
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G
#SBATCH --time=00:30:00
#SBATCH --output=/sfs/gpfs/tardis/home/qzf7nj/nerf/local_artifacts/fsgr_research/20261106_fsgr_benefit_harm_v1/b1_teacher_binding_20261107_v1/slurm-%j.out
#SBATCH --error=/sfs/gpfs/tardis/home/qzf7nj/nerf/local_artifacts/fsgr_research/20261106_fsgr_benefit_harm_v1/b1_teacher_binding_20261107_v1/slurm-%j.err

set -euo pipefail
export CUDA_VISIBLE_DEVICES=''
cd /sfs/gpfs/tardis/home/qzf7nj/nerf/local_artifacts/fsgr_research/20261106_fsgr_benefit_harm_v1/b1_teacher_binding_20261107_v1
sha256sum -c INPUT_LOCK.sha256
exec /home/qzf7nj/.conda/envs/ns2/bin/python verify_bytes.py \
  --draft-t02 CATALOG_t02_DRAFT.json --sha-t02 879e7c05ed4d5c0d1818c7940dc3d7366d7fed82652dd0727c9ca97aba520ae4 \
  --draft-t04 CATALOG_t04_DRAFT.json --sha-t04 09dcc718124e1d44d9368cce58e720b52c6b23fe7afcc6273ddc3694c7a2e71d \
  --output-root /sfs/gpfs/tardis/home/qzf7nj/nerf/local_artifacts/fsgr_research/20261106_fsgr_benefit_harm_v1/b1_teacher_binding_20261107_v1
