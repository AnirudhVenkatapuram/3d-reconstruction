#!/bin/bash
#SBATCH --account=ml_at_uva
#SBATCH --partition=standard
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=00:10:00
set -euo pipefail
ulimit -v unlimited
ulimit -s 8192
source /sfs/gpfs/tardis/home/qzf7nj/nerf/local_artifacts/fsgr_research/20261019_footprint_v2/source/scripts/slurm_common.sh
slurm_activate_conda ns2
module load gcc/11.4.0
module load cuda/12.8.0
export PYTHONNOUSERSITE=1
export PYTEST_DISABLE_PLUGIN_AUTOLOAD=1
export TORCHINDUCTOR_COMPILE_THREADS=1
export OPENBLAS_NUM_THREADS=4
export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4
export PYTHONPATH=/sfs/gpfs/tardis/home/qzf7nj/nerf/local_artifacts/fsgr_research/20261019_appearance_controls/test_driver:/sfs/gpfs/tardis/home/qzf7nj/nerf/github/jhapl-nerf/fsgr
exec /home/qzf7nj/.conda/envs/ns2/bin/python /sfs/gpfs/tardis/home/qzf7nj/nerf/local_artifacts/fsgr_research/analyze_footprint_parameters.py /sfs/gpfs/tardis/home/qzf7nj/nerf/local_artifacts/fsgr_research/20261019_footprint_v2
