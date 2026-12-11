#!/usr/bin/env bash
# Build a line camera path from transforms.json and render MP4 with ns-render camera-path.
set -euo pipefail
PACK_DIR="${NERF_PACK:-.}"
CONFIG="${CONFIG:-$(find "${PACK_DIR}/outputs" -name config.yml 2>/dev/null | sort | tail -1)}"
START_I="${START_I:-0}"
END_I="${END_I:--1}"
STEPS="${STEPS:-120}"
FLY_SECONDS="${FLY_SECONDS:-6}"
OUT_MP4="${OUT_MP4:-${PACK_DIR}/renders/flythrough_line.mp4}"

if [[ -z "${CONFIG}" || ! -f "${CONFIG}" ]]; then
  echo "Set CONFIG=.../config.yml or export NERF_PACK with outputs/" >&2
  exit 1
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PATH_JSON="${PACK_DIR}/camera_line_path.json"

python3 "${SCRIPT_DIR}/render/build_line_camera_path.py" \
  "${PACK_DIR}/transforms.json" \
  -o "${PATH_JSON}" \
  --start-i "${START_I}" \
  --end-i "${END_I}" \
  --steps "${STEPS}" \
  --seconds "${FLY_SECONDS}"

cd "${PACK_DIR}"
ns-render camera-path \
  --load-config "${CONFIG}" \
  --camera-path-filename "${PATH_JSON}" \
  --output-path "${OUT_MP4}" \
  --rendered-output-names rgb

echo "Wrote ${OUT_MP4}"
