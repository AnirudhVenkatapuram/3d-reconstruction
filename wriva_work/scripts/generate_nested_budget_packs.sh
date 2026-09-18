#!/usr/bin/env bash
# Generate nested capture-budget packs (100% / 90% / 75% of the SAME train pool).
# Val/test stems are identical across packs; only |train| shrinks.
#
#   cd jhapl-nerf && bash wriva_work/scripts/generate_nested_budget_packs.sh
#   TRAIN_INCL=1 bash wriva_work/scripts/generate_nested_budget_packs.sh
#     → reconstruction packs: train = nested_train ∪ val ∪ test
#
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
: "${USER:=$(whoami)}"

# shellcheck source=resolve_ns2_python.sh
source "${SCRIPT_DIR}/resolve_ns2_python.sh"
resolve_ns2_python
PY="${NS2_PYTHON}"

# Prefer a pack that still has images/ (raw export may be transforms-only).
SOURCE_PACK="${SOURCE_PACK:-/scratch/${USER}/wriva/wriva_work_exports/t02_v01_s00_input_locked_v2_100}"
EXPORTS="${EXPORTS:-/scratch/${USER}/wriva/wriva_work_exports}"
TRAIN_INCL="${TRAIN_INCL:-0}"
if [[ "${TRAIN_INCL}" == "1" ]]; then
  PACK100="${PACK100:-${EXPORTS}/t02_v01_s00_input_nested_100_train_incl}"
  PACK90="${PACK90:-${EXPORTS}/t02_v01_s00_input_nested_90_train_incl}"
  PACK75="${PACK75:-${EXPORTS}/t02_v01_s00_input_nested_75_train_incl}"
  INCL_FLAG=(--train-includes-eval)
  ASSERT_EXTRA=(--allow-train-includes-eval)
else
  PACK100="${PACK100:-${EXPORTS}/t02_v01_s00_input_nested_100}"
  PACK90="${PACK90:-${EXPORTS}/t02_v01_s00_input_nested_90}"
  PACK75="${PACK75:-${EXPORTS}/t02_v01_s00_input_nested_75}"
  INCL_FLAG=()
  ASSERT_EXTRA=()
fi
TEST_FRAC="${TEST_FRAC:-0.1}"
VAL_FRAC="${VAL_FRAC:-0.05}"
SEED="${SEED:-0}"

GEN="${SCRIPT_DIR}/generate_locked_splits.py"
ASSERT="${SCRIPT_DIR}/assert_nested_budget_packs.py"

echo "=== Nested budget packs from ${SOURCE_PACK} (TRAIN_INCL=${TRAIN_INCL}) ==="
echo "  100% -> ${PACK100}"
echo "  90%  -> ${PACK90}"
echo "  75%  -> ${PACK75}"

"${PY}" "${GEN}" "${SOURCE_PACK}" \
  --out "${PACK100}" \
  --test-fraction "${TEST_FRAC}" --val-fraction "${VAL_FRAC}" --seed "${SEED}" \
  --split-mode sorted \
  "${INCL_FLAG[@]}"

"${PY}" "${GEN}" "${SOURCE_PACK}" \
  --out "${PACK90}" \
  --test-fraction "${TEST_FRAC}" --val-fraction "${VAL_FRAC}" --seed "${SEED}" \
  --split-mode sorted \
  --train-subset-fraction 0.90 \
  "${INCL_FLAG[@]}"

"${PY}" "${GEN}" "${SOURCE_PACK}" \
  --out "${PACK75}" \
  --test-fraction "${TEST_FRAC}" --val-fraction "${VAL_FRAC}" --seed "${SEED}" \
  --split-mode sorted \
  --train-subset-fraction 0.75 \
  "${INCL_FLAG[@]}"

"${PY}" "${ASSERT}" \
  --pack100 "${PACK100}" \
  --pack90 "${PACK90}" \
  --pack75 "${PACK75}" \
  "${ASSERT_EXTRA[@]}"

echo "Nested packs ready under ${EXPORTS}"
