#!/bin/bash
#SBATCH -A spinquest_standard
#SBATCH -p standard
#SBATCH -c 4
#SBATCH -t 0:30:00
#SBATCH -J wriva_locked_splits
#SBATCH -o slurm_logs/%x_%j.out
#SBATCH -e slurm_logs/%x_%j.err
#
# CPU-only: generate manifest-locked Nerfstudio packs (transforms_train/val/test).
# Set NERF_PACK to the full WRIVA pack with transforms.json + images/.
#
#   export NERF_PACK=/scratch/$USER/wriva/wriva_work_exports/t02_v01_s00_input
#   cd /path/to/nerf && sbatch wriva_work/scripts/sbatch_locked_splits_prep.slurm
#
# Training (nerfacto / splatfacto) still requires a GPU job — see SPLIT_PROTOCOL_V2.md

set -euo pipefail
: "${USER:=$(whoami)}"
NERF_PACK="${NERF_PACK:-/scratch/${USER}/wriva/wriva_work_exports/t02_v01_s00_input}"
OUT_BASE="${OUT_BASE:-${NERF_PACK}_locked_v2}"
SCRIPT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/generate_locked_splits.py"

echo "=== Job ${SLURM_JOB_ID:-local} host=$(hostname) date=$(date -Is) ==="
echo "NERF_PACK=${NERF_PACK}"
echo "OUT_BASE=${OUT_BASE}"

if [[ ! -f "${NERF_PACK}/transforms.json" ]]; then
  echo "Missing ${NERF_PACK}/transforms.json" >&2
  exit 1
fi

python3 "${SCRIPT}" "${NERF_PACK}" \
  --out "${OUT_BASE}_100" \
  --test-fraction 0.1 --val-fraction 0.05 --seed 0 --split-mode sorted \
  --copy-images

python3 "${SCRIPT}" "${NERF_PACK}" \
  --out "${OUT_BASE}_75" \
  --test-fraction 0.1 --val-fraction 0.05 --seed 0 --split-mode sorted \
  --train-subset-fraction 0.75 \
  --copy-images

echo "Checking val/test parity..."
if diff -q "${OUT_BASE}_100/transforms_val.json" "${OUT_BASE}_75/transforms_val.json"; then
  echo "OK: transforms_val.json match"
else
  echo "ERROR: val transforms differ" >&2
  exit 1
fi
if diff -q "${OUT_BASE}_100/transforms_test.json" "${OUT_BASE}_75/transforms_test.json"; then
  echo "OK: transforms_test.json match"
else
  echo "ERROR: test transforms differ" >&2
  exit 1
fi

echo "Done: ${OUT_BASE}_100 and ${OUT_BASE}_75"
