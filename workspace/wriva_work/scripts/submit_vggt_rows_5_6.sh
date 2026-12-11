#!/usr/bin/env bash
# Submit VGGT rows 5–6 only (locked v2 100% pack).
#
#   cd /home/qzf7nj/nerf && bash wriva_work/scripts/submit_vggt_rows_5_6.sh
#
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
: "${USER:=$(whoami)}"
: "${SLURM_ACCOUNT:=ml_at_uva}"
PACK="${PACK:-/scratch/${USER}/wriva/wriva_work_exports/t02_v01_s00_input_locked_v2_100}"
VGGT_REPO="${VGGT_REPO:-/scratch/${USER}/vggt}"

if [[ ! -f "${VGGT_REPO}/demo_colmap.py" ]]; then
  echo "Missing ${VGGT_REPO}/demo_colmap.py — clone full VGGT repo first." >&2
  exit 1
fi

cd "${REPO_ROOT}"
mkdir -p slurm_logs

VGGT_INF="$(sbatch --parsable -A "${SLURM_ACCOUNT}" \
  --export=PACK="${PACK}",LABEL=100pct,VGGT_REPO="${VGGT_REPO}" \
  --array=0 "${SCRIPT_DIR}/sbatch_vggt_locked_v2.slurm")"
VGGT_NERF="$(sbatch --parsable -A "${SLURM_ACCOUNT}" --dependency=afterok:${VGGT_INF} \
  --export=PACK="${PACK}",LABEL=100pct,VGGT_REPO="${VGGT_REPO}" \
  --array=1 "${SCRIPT_DIR}/sbatch_vggt_locked_v2.slurm")"
VGGT_SPLAT="$(sbatch --parsable -A "${SLURM_ACCOUNT}" --dependency=afterok:${VGGT_INF} \
  --export=PACK="${PACK}",LABEL=100pct,VGGT_REPO="${VGGT_REPO}" \
  --array=2 "${SCRIPT_DIR}/sbatch_vggt_locked_v2.slurm")"
VGGT_MET="$(sbatch --parsable -A "${SLURM_ACCOUNT}" --dependency=afterok:${VGGT_NERF}:${VGGT_SPLAT} \
  --export=PACK="${PACK}",LABEL=100pct \
  "${SCRIPT_DIR}/sbatch_vggt_locked_v2_metrics.slurm")"

cat <<EOF
Submitted VGGT rows 5–6 from ${REPO_ROOT}

  inference=${VGGT_INF}
  nerf=${VGGT_NERF}
  splat=${VGGT_SPLAT}
  metrics=${VGGT_MET}

Logs: slurm_logs/vggt_locked_*.out
EOF
