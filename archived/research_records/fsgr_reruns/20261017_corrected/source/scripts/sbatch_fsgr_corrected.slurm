#!/bin/bash
#SBATCH --account=ml_at_uva
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --constraint=a6000
#SBATCH --cpus-per-task=4
#SBATCH --mem=128G
#SBATCH --time=24:00:00
#SBATCH --job-name=fsgr_corrected

set -euo pipefail
: "${FSGR_RUN_DIR:?Set by submit_fsgr_corrected.py}"
: "${FSGR_STAGE:?Set by submit_fsgr_corrected.py}"
module load gcc/11.4.0 2>/dev/null || true
module load cuda/12.4.1 2>/dev/null || true
export PYTHONNOUSERSITE=1
export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4
export PYTHONPATH="${FSGR_RUN_DIR}/source/python"
export HF_HUB_OFFLINE=1
export HF_HUB_DISABLE_TELEMETRY=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PATH="${HOME}/.conda/envs/ns2/bin:${PATH}"
python -u "${FSGR_RUN_DIR}/source/scripts/run_fsgr_corrected_job.py" \
  --run-dir "${FSGR_RUN_DIR}" --stage "${FSGR_STAGE}" --variant "${FSGR_VARIANT:-}"
