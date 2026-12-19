#!/bin/bash
#SBATCH --account=ml_at_uva
#SBATCH --partition=standard
#SBATCH --cpus-per-task=2
#SBATCH --mem=12G
#SBATCH --time=00:15:00
#SBATCH --job-name=u1_config_preflight
set -uo pipefail
export CUDA_VISIBLE_DEVICES=""
export OMP_NUM_THREADS=1
P=/sfs/gpfs/tardis/home/qzf7nj/nerf/local_artifacts/fsgr_research/20261106_understanding_allocation_v1/u1/source_worker/config_preflight_v1
/home/qzf7nj/.conda/envs/ns2/bin/python "$P/run.py" t02
A=$?
/home/qzf7nj/.conda/envs/ns2/bin/python "$P/run.py" t04
B=$?
if (( A != 0 || B != 0 )); then exit 1; fi
