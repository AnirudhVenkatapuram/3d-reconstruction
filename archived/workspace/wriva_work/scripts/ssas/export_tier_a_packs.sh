#!/usr/bin/env bash
# Export Tier A WRIVA scenes to wriva_work_exports (login node).
set -euo pipefail
: "${USER:=$(whoami)}"
TIER1="${TIER1:-/scratch/${USER}/wriva/tier1}"
EXPORTS="${EXPORTS:-/scratch/${USER}/wriva/wriva_work_exports}"
NERF_ROOT="${NERF_ROOT:-/home/qzf7nj/nerf}"
EXPORT_PY="${NERF_ROOT}/github/jhapl-nerf/scripts/wriva/export_nerfstudio.py"

declare -A SCENES=(
  [t02_v01_s00_input]="camera-models/t02_v01_s00_r08_CameraModels_A01"
  [t04_v01_s02_input]="varying-altitudes/t04_v01_s02_r06_VaryingAltitudes_A01"
  [t04_v01_s00_input]="varying-altitudes/t04_v01_s00_r06_VaryingAltitudes_A01"
  [t03_v01_s00_input]="reconstructed-area/t03_v01_s00_r06_ReconstructedArea_A01"
)

for pack in "${!SCENES[@]}"; do
  rel="${SCENES[$pack]}"
  scene="${TIER1}/${rel}"
  out="${EXPORTS}/${pack}"
  if [[ ! -d "${scene}/input/images" && ! -d "${scene}/images" ]]; then
    echo "Skip missing ${scene}" >&2
    continue
  fi
  echo "Export ${pack} <- ${scene}"
  python "${EXPORT_PY}" "${scene}" -o "${out}" --mode input
  profile="overlap"
  if [[ "${pack}" == *"s02"* || "${pack}" == *"t03"* ]]; then
    profile="cross_altitude"
  fi
  ssas-build-splits --pack "${out}" --profile "${profile}" --scene "${scene}" || true
  python "${NERF_ROOT}/wriva_work/scripts/patch_locked_pack_split_filenames.py" "${out}" || true
done
