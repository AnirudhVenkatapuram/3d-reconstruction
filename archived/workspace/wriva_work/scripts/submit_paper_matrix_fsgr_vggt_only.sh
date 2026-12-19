#!/usr/bin/env bash
# Resubmit FSGR 75% + VGGT rows only (after fixing /scratch/$USER/vggt clone).
#
#   export VGGT_REPO=/scratch/$USER/vggt   # must contain demo_colmap.py
#   cd /home/qzf7nj/nerf && bash wriva_work/scripts/submit_paper_matrix_fsgr_vggt_only.sh
#
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
FSGR_DIR="${REPO_ROOT}/fsgr/scripts"
: "${USER:=$(whoami)}"
PACK="${PACK:-/scratch/${USER}/wriva/wriva_work_exports/t02_v01_s00_input_locked_v2_100}"
PACK75="${PACK75:-/scratch/${USER}/wriva/wriva_work_exports/t02_v01_s00_input_locked_v2_75}"
VGGT_REPO="${VGGT_REPO:-/scratch/${USER}/vggt}"

if [[ ! -f "${VGGT_REPO}/demo_colmap.py" ]]; then
  echo "Missing ${VGGT_REPO}/demo_colmap.py — clone full VGGT repo first." >&2
  exit 1
fi

cd "${REPO_ROOT}"
mkdir -p slurm_logs

FSGR_PID="$(sbatch --parsable --export=NERF_PACK="${PACK75}" "${FSGR_DIR}/sbatch_fsgr_precompute.slurm")"
FSGR_TID="$(sbatch --parsable --dependency=afterok:${FSGR_PID} --export=NERF_PACK="${PACK75}" "${FSGR_DIR}/sbatch_fsgr_locked_v2.slurm")"
FSGR_MID="$(sbatch --parsable --dependency=afterok:${FSGR_TID} --export=NERF_PACK="${PACK75}",LABEL=fsgr_explicit_75pct "${FSGR_DIR}/sbatch_fsgr_metrics.slurm")"
echo "FSGR 75%: ${FSGR_PID} -> ${FSGR_TID} -> ${FSGR_MID}"

VGGT_INF="$(sbatch --parsable --export=PACK="${PACK}",LABEL=100pct,VGGT_REPO="${VGGT_REPO}" --array=0 "${SCRIPT_DIR}/sbatch_vggt_locked_v2.slurm")"
VGGT_NERF="$(sbatch --parsable --dependency=afterok:${VGGT_INF} --export=PACK="${PACK}",LABEL=100pct,VGGT_REPO="${VGGT_REPO}" --array=1 "${SCRIPT_DIR}/sbatch_vggt_locked_v2.slurm")"
VGGT_SPLAT="$(sbatch --parsable --dependency=afterok:${VGGT_INF} --export=PACK="${PACK}",LABEL=100pct,VGGT_REPO="${VGGT_REPO}" --array=2 "${SCRIPT_DIR}/sbatch_vggt_locked_v2.slurm")"
VGGT_MET="$(sbatch --parsable --dependency=afterok:${VGGT_NERF}:${VGGT_SPLAT} --export=PACK="${PACK}",LABEL=100pct "${SCRIPT_DIR}/sbatch_vggt_locked_v2_metrics.slurm")"
echo "VGGT: ${VGGT_INF} -> ${VGGT_NERF} + ${VGGT_SPLAT} -> ${VGGT_MET}"
