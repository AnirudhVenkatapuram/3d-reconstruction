#!/bin/bash
#SBATCH --account=ml_at_uva
#SBATCH --partition=standard
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=00:15:00
#SBATCH --job-name=b4_prefix_draft_check
set -euo pipefail
cd /sfs/gpfs/tardis/home/qzf7nj/nerf/local_artifacts/fsgr_research/20261106_fsgr_benefit_harm_v1/b4_scene_prefix_preparation_20261107_v2
sha256sum -c PREFIX_LOCK.sha256
export CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1
if /home/qzf7nj/.conda/envs/ns2/bin/python prefix_worker.py --index 0 > draft_check.stdout 2> draft_check.stderr; then
  echo 'ERROR: draft unexpectedly executed' >&2
  exit 1
fi
if ! rg -q 'NOT RELEASED: actual B4 scene/input/teacher and prefix correctness gates remain open' draft_check.stderr; then
  cat draft_check.stderr >&2
  exit 1
fi
printf 'PASS_DRAFT_FAILS_CLOSED_NO_PREFIX_JOB\n'
