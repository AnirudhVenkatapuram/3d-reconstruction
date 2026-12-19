#!/usr/bin/env bash
# Full SSAS pipeline for A1 pack with Slurm dependencies.
#   export SCENE=/scratch/$USER/wriva/tier1/varying-altitudes/t04_v01_s02_r06_VaryingAltitudes_A01
#   export PACK=/scratch/$USER/wriva/wriva_work_exports/t04_v01_s02_input
#   bash ssas/scripts/submit_ssas_pipeline_a1.sh
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
NERF_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
: "${SCENE:?Set SCENE}"
: "${PACK:?Set PACK}"
export SCENE PACK SPLIT_PROFILE="${SPLIT_PROFILE:-cross_altitude}"
export NERF_ROOT

if ! command -v sbatch >/dev/null 2>&1; then
  echo "sbatch not found" >&2
  exit 1
fi

mkdir -p "${NERF_ROOT}/ssas/slurm_logs"
EID="$(sbatch --parsable --export=ALL,SCENE="${SCENE}",PACK="${PACK}",SPLIT_PROFILE="${SPLIT_PROFILE}",NERF_ROOT="${NERF_ROOT}" \
  "${SCRIPT_DIR}/sbatch_ssas_export_pack.slurm")"
echo "export: ${EID}"

PID="$(sbatch --parsable --dependency=afterok:"${EID}" --export=ALL,PACK="${PACK}" \
  "${SCRIPT_DIR}/sbatch_ssas_precompute.slurm")"
echo "precompute: ${PID}"

MID="$(sbatch --parsable --dependency=afterok:"${PID}" --export=ALL,PACK="${PACK}" \
  "${SCRIPT_DIR}/sbatch_ssas_mast3r.slurm")"
echo "mast3r+geometry: ${MID}"

TID="$(sbatch --parsable --dependency=afterok:"${MID}" --export=ALL,PACK="${PACK}",NERF_PACK="${PACK}" \
  "${SCRIPT_DIR}/sbatch_ssas_train.slurm")"
echo "train: ${TID}"

echo "After training, set CONFIG to config.yml under ${PACK}/outputs_ssas_* and run sbatch_ssas_eval.slurm"
