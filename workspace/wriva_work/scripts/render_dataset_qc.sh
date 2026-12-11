#!/usr/bin/env bash
# Quick QC render: compare gt-rgb vs rgb on one split (requires a trained config).
set -euo pipefail
PACK_DIR="${NERF_PACK:-.}"
CONFIG="${CONFIG:-$(find "${PACK_DIR}/outputs" -name config.yml 2>/dev/null | sort | tail -1)}"
if [[ -z "${CONFIG}" || ! -f "${CONFIG}" ]]; then
  echo "Set CONFIG=.../config.yml or run from pack with outputs/" >&2
  exit 1
fi

cd "${PACK_DIR}"
OUT="${PACK_DIR}/renders/qc_$(date +%Y%m%d_%H%M%S)"
mkdir -p "${OUT}"
# First frame only via ns-render dataset doesn't support slice — use small subset or full train.
ns-render dataset \
  --load-config "${CONFIG}" \
  --data . \
  --split train \
  --output-path "${OUT}" \
  --rendered-output-names gt-rgb rgb depth

echo "QC renders under ${OUT}"
