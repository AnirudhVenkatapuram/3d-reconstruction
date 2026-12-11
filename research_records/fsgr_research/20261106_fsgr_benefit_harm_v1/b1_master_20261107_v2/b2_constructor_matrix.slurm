#!/bin/bash
#SBATCH --job-name=b1_b2_ctor
#SBATCH --account=ml_at_uva
#SBATCH --partition=standard
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=01:00:00
#SBATCH --output=local_artifacts/fsgr_research/20261106_fsgr_benefit_harm_v1/b1_master_20261107_v2/b2_constructor_matrix_%j.out
set -euo pipefail
cd /sfs/gpfs/tardis/home/qzf7nj/nerf
echo '7b2c492cb48a267a7764570b87614ff590227fdbba2b24f0c53d8121af4bc611  local_artifacts/fsgr_research/20261106_fsgr_benefit_harm_v1/b1_b2_prepared_harness_20261107_v1/matrix_check.py' | sha256sum -c -
echo '5b28b8c7f73da2ef8419326bfa8338d729f859434230ce9263d36b94edf040c8  local_artifacts/fsgr_research/20261106_fsgr_benefit_harm_v1/b1_b2_prepared_harness_20261107_v1/prepare_b2.py' | sha256sum -c -
export CUDA_VISIBLE_DEVICES=''
/home/qzf7nj/.conda/envs/ns2/bin/python local_artifacts/fsgr_research/20261106_fsgr_benefit_harm_v1/b1_b2_prepared_harness_20261107_v1/matrix_check.py --output local_artifacts/fsgr_research/20261106_fsgr_benefit_harm_v1/b1_master_20261107_v2/B2_CONSTRUCTOR_MATRIX_RESULT.json
