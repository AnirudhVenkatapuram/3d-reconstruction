#!/usr/bin/env bash
# Submit FSGR precompute -> train -> metrics with Slurm dependencies.
#
#   export NERF_PACK=/scratch/$USER/wriva/wriva_work_exports/t02_v01_s00_input_locked_v2_100
#   bash ${REPO_ROOT:-$HOME/nerf}/fsgr/scripts/submit_fsgr_pipeline.sh
#
# Set NERF_PACK to whichever pack you want (locked_v2_100, locked_v2_75, ...).
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
: "${USER:=$(whoami)}"
NERF_PACK="${NERF_PACK:-/scratch/${USER}/wriva/wriva_work_exports/t02_v01_s00_input_locked_v2_100}"
export NERF_PACK
LABEL="${LABEL:-fsgr_explicit_100pct}"

PRECOMPUTE="${SCRIPT_DIR}/sbatch_fsgr_precompute.slurm"
TRAIN="${SCRIPT_DIR}/sbatch_fsgr_locked_v2.slurm"
METRICS="${SCRIPT_DIR}/sbatch_fsgr_metrics.slurm"

if ! command -v sbatch >/dev/null 2>&1; then
  echo "sbatch not found -- run on the cluster login node." >&2
  exit 1
fi

PID="$(sbatch --parsable "${PRECOMPUTE}")"
echo "Submitted precompute: ${PID}"

TID="$(sbatch --parsable --dependency=afterok:"${PID}" "${TRAIN}")"
echo "Submitted training (after precompute): ${TID}"

MID="$(sbatch --parsable --dependency=afterok:"${TID}" --export=ALL,NERF_PACK="${NERF_PACK}",LABEL="${LABEL}" "${METRICS}")"
echo "Submitted metrics (after training): ${MID}"
echo "When complete, append paired rows to wriva_work/METRICS_LOCKED_V2.md."
