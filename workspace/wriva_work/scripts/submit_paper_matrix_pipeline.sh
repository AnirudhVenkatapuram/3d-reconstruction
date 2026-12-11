#!/usr/bin/env bash
# Submit the full 7-row paper matrix pipeline on locked v2 100% pack.
#
#   cd /home/qzf7nj/nerf && bash wriva_work/scripts/submit_paper_matrix_pipeline.sh
#
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
FSGR_DIR="/home/qzf7nj/nerf/fsgr/scripts"
: "${USER:=$(whoami)}"
PACK="${PACK:-/scratch/${USER}/wriva/wriva_work_exports/t02_v01_s00_input_locked_v2_100}"
PACK75="${PACK75:-/scratch/${USER}/wriva/wriva_work_exports/t02_v01_s00_input_locked_v2_75}"
MATRIX_LABEL="${MATRIX_LABEL:-100pct}"

if ! command -v sbatch >/dev/null 2>&1; then
  echo "sbatch not found — run on the Rivanna login node." >&2
  exit 1
fi

mkdir -p "${REPO_ROOT}/slurm_logs"
cd "${REPO_ROOT}"

echo "=== Paper matrix pipeline (PACK=${PACK}, MATRIX_LABEL=${MATRIX_LABEL}) ==="
echo "Working directory for slurm_logs: $(pwd)"

# FSGR 75% — do NOT use --export=ALL (would leak LABEL into other jobs)
FSGR_PID="$(sbatch --parsable \
  --export=NERF_PACK="${PACK75}" \
  "${FSGR_DIR}/sbatch_fsgr_precompute.slurm")"
FSGR_TID="$(sbatch --parsable --dependency=afterok:${FSGR_PID} \
  --export=NERF_PACK="${PACK75}" \
  "${FSGR_DIR}/sbatch_fsgr_locked_v2.slurm")"
FSGR_MID="$(sbatch --parsable --dependency=afterok:${FSGR_TID} \
  --export=NERF_PACK="${PACK75}",LABEL=fsgr_explicit_75pct \
  "${FSGR_DIR}/sbatch_fsgr_metrics.slurm")"
echo "FSGR 75%: precompute=${FSGR_PID} train=${FSGR_TID} metrics=${FSGR_MID}"

# COLMAP rows 3–4
COLMAP_SFM="$(sbatch --parsable \
  --export=PACK="${PACK}",LABEL="${MATRIX_LABEL}" \
  "${SCRIPT_DIR}/sbatch_colmap_locked_v2_sfm.slurm")"
COLMAP_TRAIN="$(sbatch --parsable --dependency=afterok:${COLMAP_SFM} \
  --export=PACK="${PACK}",LABEL="${MATRIX_LABEL}" \
  "${SCRIPT_DIR}/sbatch_colmap_locked_v2_train.slurm")"
COLMAP_MET="$(sbatch --parsable --dependency=afterok:${COLMAP_TRAIN} \
  --export=PACK="${PACK}",LABEL="${MATRIX_LABEL}" \
  "${SCRIPT_DIR}/sbatch_colmap_locked_v2_metrics.slurm")"
echo "COLMAP: sfm=${COLMAP_SFM} train=${COLMAP_TRAIN} metrics=${COLMAP_MET}"

# VGGT rows 5–6
VGGT_INF="$(sbatch --parsable \
  --export=PACK="${PACK}",LABEL="${MATRIX_LABEL}" \
  --array=0 "${SCRIPT_DIR}/sbatch_vggt_locked_v2.slurm")"
VGGT_NERF="$(sbatch --parsable --dependency=afterok:${VGGT_INF} \
  --export=PACK="${PACK}",LABEL="${MATRIX_LABEL}" \
  --array=1 "${SCRIPT_DIR}/sbatch_vggt_locked_v2.slurm")"
VGGT_SPLAT="$(sbatch --parsable --dependency=afterok:${VGGT_INF} \
  --export=PACK="${PACK}",LABEL="${MATRIX_LABEL}" \
  --array=2 "${SCRIPT_DIR}/sbatch_vggt_locked_v2.slurm")"
VGGT_MET="$(sbatch --parsable --dependency=afterok:${VGGT_NERF}:${VGGT_SPLAT} \
  --export=PACK="${PACK}",LABEL="${MATRIX_LABEL}" \
  "${SCRIPT_DIR}/sbatch_vggt_locked_v2_metrics.slurm")"
echo "VGGT: inference=${VGGT_INF} nerf=${VGGT_NERF} splat=${VGGT_SPLAT} metrics=${VGGT_MET}"

cat <<EOF

Submitted from ${REPO_ROOT}. Logs: slurm_logs/

After jobs complete:
  python wriva_work/scripts/aggregate_paper_table.py
  conda activate ns2 && python wriva_work/scripts/generate_paper_matrix_bars.py

Job IDs:
  FSGR:    ${FSGR_PID} -> ${FSGR_TID} -> ${FSGR_MID}
  COLMAP:  ${COLMAP_SFM} -> ${COLMAP_TRAIN} -> ${COLMAP_MET}
  VGGT:    ${VGGT_INF} -> ${VGGT_NERF} + ${VGGT_SPLAT} -> ${VGGT_MET}
EOF
