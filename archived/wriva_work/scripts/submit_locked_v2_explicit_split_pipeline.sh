#!/usr/bin/env bash
# Submit GPU retrain array, then metrics with Slurm dependency (Rivanna).
#
#   export PACK100=/scratch/$USER/wriva/wriva_work_exports/t02_v01_s00_input_locked_v2_100
#   export PACK75=/scratch/$USER/wriva/wriva_work_exports/t02_v01_s00_input_locked_v2_75
#   bash ${REPO_ROOT:-$HOME/nerf}/wriva_work/scripts/submit_locked_v2_explicit_split_pipeline.sh
#
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RETRAIN="${SCRIPT_DIR}/sbatch_locked_v2_retrain_explicit_split_array.slurm"
METRICS="${SCRIPT_DIR}/sbatch_locked_v2_metrics_explicit_split.slurm"

if ! command -v sbatch >/dev/null 2>&1; then
  echo "sbatch not found — run on the cluster login node." >&2
  exit 1
fi

echo "Patching packs (train/val/test_filenames in transforms.json)..."
python "${SCRIPT_DIR}/patch_locked_pack_split_filenames.py" "${PACK100:?Set PACK100}"
python "${SCRIPT_DIR}/patch_locked_pack_split_filenames.py" "${PACK75:?Set PACK75}"

RID="$(sbatch --parsable "${RETRAIN}")"
echo "Submitted retrain array: ${RID}"

MID="$(sbatch --parsable --dependency=afterok:"${RID}" "${METRICS}")"
echo "Submitted metrics (after retrain): ${MID}"
echo "INCLUDE_NERFACTO=1 is default in metrics script; override with INCLUDE_NERFACTO=0 if needed."
