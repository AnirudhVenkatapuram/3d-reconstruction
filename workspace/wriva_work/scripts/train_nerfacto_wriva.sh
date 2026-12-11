#!/usr/bin/env bash
# Train Nerfacto on a WRIVA Nerfstudio pack (directory with transforms.json + images/).
# Disables the default scene collider by default — narrow near/far colliders often cause
# flat RGB / garbage depth after auto_scale_poses (see plan / diagnostics).
#
# Usage:
#   export NERF_PACK=/scratch/$USER/wriva/wriva_work_exports/t02_v01_s00_input
#   bash train_nerfacto_wriva.sh
#
set -euo pipefail
PACK_DIR="${NERF_PACK:-.}"
MAX_ITER="${MAX_ITER:-20000}"

cd "${PACK_DIR}"

ns-train nerfacto \
  --max-num-iterations "${MAX_ITER}" \
  --pipeline.model.enable-collider False \
  --viewer.quit-on-train-completion True \
  nerfstudio-data --data .
