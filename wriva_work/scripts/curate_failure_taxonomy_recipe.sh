#!/usr/bin/env bash
# Curate Paper 1 failure-taxonomy panels into $FAILURE_TAXONOMY_ROOT.
# Requires metrics renders on scratch after nested (and optionally interleaved) jobs.
#
#   export FAILURE_TAXONOMY_ROOT=$HOME/nerf/local_artifacts/failure_taxonomy
#   bash wriva_work/scripts/curate_failure_taxonomy_recipe.sh
#
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
: "${USER:=$(whoami)}"

# shellcheck source=resolve_ns2_python.sh
source "${SCRIPT_DIR}/resolve_ns2_python.sh"
resolve_ns2_python
PY="${NS2_PYTHON}"

EXPORTS="${EXPORTS:-/scratch/${USER}/wriva/wriva_work_exports}"
PACK100="${PACK_NESTED_100:-${EXPORTS}/t02_v01_s00_input_nested_100}"
PACK90="${PACK_NESTED_90:-${EXPORTS}/t02_v01_s00_input_nested_90}"
PACK75="${PACK_NESTED_75:-${EXPORTS}/t02_v01_s00_input_nested_75}"
PACK_INT="${PACK_INTERLEAVED:-${EXPORTS}/t02_v01_s00_input_locked_v2_100_interleaved}"
# Fallback: older contiguous pack for style panels until nested metrics land
PACK_LEGACY100="${PACK_LEGACY100:-${EXPORTS}/t02_v01_s00_input_locked_v2_100}"

ROOT="${FAILURE_TAXONOMY_ROOT:-${HOME}/nerf/local_artifacts/failure_taxonomy}"
mkdir -p "${ROOT}"
cd "${REPO_ROOT}"

CURATE="${SCRIPT_DIR}/curate_failure_taxonomy_panels.py"

run_curate() {
  local PACK="$1" LABEL="$2" PROTO="$3"
  shift 3
  if [[ ! -d "${PACK}/metrics_eval_locked_v2_explicit_split" ]]; then
    echo "SKIP ${PROTO}: no metrics dir under ${PACK}" >&2
    return 0
  fi
  echo "=== Curating ${PROTO} from ${PACK} (label=${LABEL}) ==="
  "${PY}" "${CURATE}" \
    --pack "${PACK}" \
    --label "${LABEL}" \
    --out-protocol "${PROTO}" \
    --assets-root "${ROOT}" \
    --stems "$@" || echo "WARN: curate failed for ${PROTO}" >&2
}

# Prefer nested packs; fall back to legacy contiguous for nested_100 style panels
if [[ -d "${PACK100}/metrics_eval_locked_v2_explicit_split" ]]; then
  run_curate "${PACK100}" "nested_100pct" "nested_100" \
    image_000095 image_000096 image_000093 image_000099
else
  run_curate "${PACK_LEGACY100}" "100pct" "nested_100" \
    image_000095 image_000096 image_000093 image_000099
fi

run_curate "${PACK90}" "nested_90pct" "nested_90" image_000095 image_000096
run_curate "${PACK75}" "nested_75pct" "nested_75" image_000095 image_000096

# Topology ablation (existing interleaved renders)
run_curate "${PACK_INT}" "interleaved" "topology_interleaved" \
  image_000010 image_000070 image_000080 image_000090

echo "Panels under ${ROOT}"
find "${ROOT}" -name '*_gt_pred.png' 2>/dev/null | head -40 || true
