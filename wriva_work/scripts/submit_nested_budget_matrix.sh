#!/usr/bin/env bash
# Nested capture-budget Paper 1 matrix (3×2 factorial × budgets 100/90/75).
#
# Master sorted train/val/test; nest ONLY the training pool at 100% / 90% / 75%.
# FSGR is OPTIONAL (INCLUDE_FSGR=1) and stays outside the factorial cells.
# Interleaved topology is NOT submitted here — use submit_interleaved_matrix.sh
# and label results as topology ablation, never as "90% capture."
#
#   cd jhapl-nerf && bash wriva_work/scripts/submit_nested_budget_matrix.sh
#   TRAIN_INCL=1 bash wriva_work/scripts/submit_nested_budget_matrix.sh  # scene reconstruction
#
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
FSGR_DIR="${REPO_ROOT}/fsgr/scripts"
: "${USER:=$(whoami)}"

# shellcheck source=resolve_ns2_python.sh
source "${SCRIPT_DIR}/resolve_ns2_python.sh"
resolve_ns2_python
PY="${NS2_PYTHON}"

EXPORTS="${EXPORTS:-/scratch/${USER}/wriva/wriva_work_exports}"
SOURCE_PACK="${SOURCE_PACK:-${EXPORTS}/t02_v01_s00_input_locked_v2_100}"
DOWNSCALE="${DOWNSCALE:-4}"
TRAIN_INCL="${TRAIN_INCL:-0}"
if [[ "${TRAIN_INCL}" == "1" ]]; then
  PACK100="${PACK100:-${EXPORTS}/t02_v01_s00_input_nested_100_train_incl}"
  PACK90="${PACK90:-${EXPORTS}/t02_v01_s00_input_nested_90_train_incl}"
  PACK75="${PACK75:-${EXPORTS}/t02_v01_s00_input_nested_75_train_incl}"
  NERF_TAG="${NERF_TAG:-outputs_ds${DOWNSCALE}_nested_tit_i30k}"
  SPLAT_TAG="${SPLAT_TAG:-gs_nested_tit}"
  ASSERT_EXTRA=(--allow-train-includes-eval)
else
  PACK100="${PACK100:-${EXPORTS}/t02_v01_s00_input_nested_100}"
  PACK90="${PACK90:-${EXPORTS}/t02_v01_s00_input_nested_90}"
  PACK75="${PACK75:-${EXPORTS}/t02_v01_s00_input_nested_75}"
  NERF_TAG="${NERF_TAG:-outputs_ds${DOWNSCALE}_nested_i30k}"
  SPLAT_TAG="${SPLAT_TAG:-gs_nested}"
  ASSERT_EXTRA=()
fi
DREAMSIM_TYPE="${DREAMSIM_TYPE:-open_clip_vitb32}"
SKIP_PACK_GEN="${SKIP_PACK_GEN:-0}"
INCLUDE_WRIVA="${INCLUDE_WRIVA:-1}"
INCLUDE_COLMAP="${INCLUDE_COLMAP:-1}"
INCLUDE_VGGT="${INCLUDE_VGGT:-1}"
INCLUDE_FSGR="${INCLUDE_FSGR:-0}"
SLURM_ACCOUNT="${SLURM_ACCOUNT:-spinquest_standard}"
SLURM_PARTITION="${SLURM_PARTITION:-gpu}"
SLURM_PARTITION_CPU="${SLURM_PARTITION_CPU:-standard}"
SBATCH_GPU=( -A "${SLURM_ACCOUNT}" -p "${SLURM_PARTITION}" )
SBATCH_CPU=( -A "${SLURM_ACCOUNT}" -p "${SLURM_PARTITION_CPU}" )

if ! command -v sbatch >/dev/null 2>&1; then
  echo "sbatch not found — run on the Rivanna login node." >&2
  exit 1
fi

# Jobs resolve scripts via SLURM_SUBMIT_DIR / NERF_ROOT (not Slurm spool BASH_SOURCE).
export NERF_ROOT="${REPO_ROOT}"

if [[ "${SKIP_PACK_GEN}" != "1" ]]; then
  SOURCE_PACK="${SOURCE_PACK}" PACK100="${PACK100}" PACK90="${PACK90}" PACK75="${PACK75}" \
    TRAIN_INCL="${TRAIN_INCL}" \
    bash "${SCRIPT_DIR}/generate_nested_budget_packs.sh"
fi

"${PY}" "${SCRIPT_DIR}/assert_nested_budget_packs.py" \
  --pack100 "${PACK100}" --pack90 "${PACK90}" --pack75 "${PACK75}" \
  "${ASSERT_EXTRA[@]}"

echo "=== Nested budget matrix (TRAIN_INCL=${TRAIN_INCL}) ==="
echo "  PACK100=${PACK100}"
echo "  PACK90=${PACK90}"
echo "  PACK75=${PACK75}"
echo "  NERF_TAG=${NERF_TAG} SPLAT_TAG=${SPLAT_TAG}"
echo "  SLURM GPU -A ${SLURM_ACCOUNT} -p ${SLURM_PARTITION}"
echo "  SLURM CPU -A ${SLURM_ACCOUNT} -p ${SLURM_PARTITION_CPU}"

WRIVA_MID=""
DS_DEPS=()

if [[ "${INCLUDE_WRIVA}" == "1" ]]; then
  WRIVA_RID="$(sbatch --parsable "${SBATCH_GPU[@]}" \
    --export=ALL,PACK100="${PACK100}",PACK90="${PACK90}",PACK75="${PACK75}",NERF_TAG="${NERF_TAG}",SPLAT_TAG="${SPLAT_TAG}",DOWNSCALE="${DOWNSCALE}" \
    "${SCRIPT_DIR}/sbatch_nested_budget_retrain_array.slurm")"
  WRIVA_MID="$(sbatch --parsable "${SBATCH_GPU[@]}" --dependency=afterok:${WRIVA_RID} \
    --export=ALL,PACK100="${PACK100}",PACK90="${PACK90}",PACK75="${PACK75}",NERF_SUB="${NERF_TAG}",SPLAT_SUB="${SPLAT_TAG}",INCLUDE_NERFACTO=1 \
    "${SCRIPT_DIR}/sbatch_nested_budget_metrics.slurm")"
  echo "WRIVA rows 1–2 (all budgets): retrain=${WRIVA_RID} metrics=${WRIVA_MID}"
  DS_DEPS+=("${WRIVA_MID}")
fi

submit_pose_pipeline() {
  local PACK="$1"
  local LABEL="$2"
  local DEPS=()

  if [[ "${INCLUDE_COLMAP}" == "1" ]]; then
    local COLMAP_SFM COLMAP_TRAIN COLMAP_MET
    # SfM is CPU-only (standard partition); train/metrics need GPU
    COLMAP_SFM="$(sbatch --parsable "${SBATCH_CPU[@]}" \
      --export=ALL,PACK="${PACK}",LABEL="${LABEL}",FORCE_FRESH=1,SKIP_TRAIN_IF_SPARSE=0,REQUIRE_QC_PASS=0 \
      "${SCRIPT_DIR}/sbatch_colmap_locked_v2_sfm.slurm")"
    COLMAP_TRAIN="$(sbatch --parsable "${SBATCH_GPU[@]}" --dependency=afterok:${COLMAP_SFM} \
      --export=ALL,PACK="${PACK}",LABEL="${LABEL}" \
      "${SCRIPT_DIR}/sbatch_colmap_locked_v2_train.slurm")"
    COLMAP_MET="$(sbatch --parsable "${SBATCH_GPU[@]}" --dependency=afterok:${COLMAP_TRAIN} \
      --export=ALL,PACK="${PACK}",LABEL="${LABEL}" \
      "${SCRIPT_DIR}/sbatch_colmap_locked_v2_metrics.slurm")"
    echo "COLMAP ${LABEL}: sfm=${COLMAP_SFM} train=${COLMAP_TRAIN} metrics=${COLMAP_MET}"
    DEPS+=("${COLMAP_MET}")
  fi

  if [[ "${INCLUDE_VGGT}" == "1" ]]; then
    local VGGT_INF VGGT_NERF VGGT_SPLAT VGGT_MET
    VGGT_INF="$(sbatch --parsable "${SBATCH_GPU[@]}" \
      --export=ALL,PACK="${PACK}",LABEL="${LABEL}" \
      --array=0 "${SCRIPT_DIR}/sbatch_vggt_locked_v2.slurm")"
    VGGT_NERF="$(sbatch --parsable "${SBATCH_GPU[@]}" --dependency=afterok:${VGGT_INF} \
      --export=ALL,PACK="${PACK}",LABEL="${LABEL}" \
      --array=1 "${SCRIPT_DIR}/sbatch_vggt_locked_v2.slurm")"
    VGGT_SPLAT="$(sbatch --parsable "${SBATCH_GPU[@]}" --dependency=afterok:${VGGT_INF} \
      --export=ALL,PACK="${PACK}",LABEL="${LABEL}" \
      --array=2 "${SCRIPT_DIR}/sbatch_vggt_locked_v2.slurm")"
    VGGT_MET="$(sbatch --parsable "${SBATCH_GPU[@]}" --dependency=afterok:${VGGT_NERF}:${VGGT_SPLAT} \
      --export=ALL,PACK="${PACK}",LABEL="${LABEL}" \
      "${SCRIPT_DIR}/sbatch_vggt_locked_v2_metrics.slurm")"
    echo "VGGT ${LABEL}: inference=${VGGT_INF} nerf=${VGGT_NERF} splat=${VGGT_SPLAT} metrics=${VGGT_MET}"
    DEPS+=("${VGGT_MET}")
  fi

  if [[ "${INCLUDE_FSGR}" == "1" ]]; then
    local FSGR_PID FSGR_TID FSGR_MID
    FSGR_PID="$(sbatch --parsable "${SBATCH_GPU[@]}" \
      --export=ALL,NERF_PACK="${PACK}" \
      "${FSGR_DIR}/sbatch_fsgr_precompute.slurm")"
    FSGR_TID="$(sbatch --parsable "${SBATCH_GPU[@]}" --dependency=afterok:${FSGR_PID} \
      --export=ALL,NERF_PACK="${PACK}" \
      "${FSGR_DIR}/sbatch_fsgr_locked_v2.slurm")"
    FSGR_MID="$(sbatch --parsable "${SBATCH_GPU[@]}" --dependency=afterok:${FSGR_TID} \
      --export=ALL,NERF_PACK="${PACK}",LABEL="fsgr_explicit_${LABEL}",METRICS_PACK="${PACK}" \
      "${FSGR_DIR}/sbatch_fsgr_metrics.slurm")"
    echo "FSGR appendix ${LABEL}: precompute=${FSGR_PID} train=${FSGR_TID} metrics=${FSGR_MID}"
    DEPS+=("${FSGR_MID}")
  fi

  if [[ ${#DEPS[@]} -gt 0 ]]; then
    local DEP_STR
    DEP_STR="$(IFS=:; echo "${DEPS[*]}")"
    local DS_JID
    DS_JID="$(sbatch --parsable "${SBATCH_GPU[@]}" --dependency=afterok:${DEP_STR} \
      --export=ALL,PACK100="${PACK}",MET_DIR="${PACK}/metrics_eval_locked_v2_explicit_split",MATRIX_LABEL="${LABEL}",DREAMSIM_TYPE="${DREAMSIM_TYPE}" \
      "${SCRIPT_DIR}/sbatch_dreamsim_7row.slurm")"
    echo "DreamSim ${LABEL}: ${DS_JID}"
    DS_DEPS+=("${DS_JID}")
  fi
}

submit_pose_pipeline "${PACK100}" "nested_100pct"
submit_pose_pipeline "${PACK90}" "nested_90pct"
submit_pose_pipeline "${PACK75}" "nested_75pct"

# DreamSim for WRIVA rows after nested metrics
if [[ -n "${WRIVA_MID}" ]]; then
  WRIVA_DS="$(sbatch --parsable "${SBATCH_GPU[@]}" --dependency=afterok:${WRIVA_MID} \
    --export=ALL,PACK100="${PACK100}",MET_DIR="${PACK100}/metrics_eval_locked_v2_explicit_split",MATRIX_LABEL="nested_100pct",DREAMSIM_TYPE="${DREAMSIM_TYPE}" \
    "${SCRIPT_DIR}/sbatch_dreamsim_7row.slurm")"
  echo "DreamSim WRIVA nested_100 pack dir: ${WRIVA_DS}"
  for PACK_LABEL in "${PACK90}:nested_90pct" "${PACK75}:nested_75pct"; do
    P="${PACK_LABEL%%:*}"
    L="${PACK_LABEL##*:}"
    DS_J="$(sbatch --parsable "${SBATCH_GPU[@]}" --dependency=afterok:${WRIVA_MID} \
      --export=ALL,PACK100="${P}",MET_DIR="${P}/metrics_eval_locked_v2_explicit_split",MATRIX_LABEL="${L}",DREAMSIM_TYPE="${DREAMSIM_TYPE}" \
      "${SCRIPT_DIR}/sbatch_dreamsim_7row.slurm")"
    echo "DreamSim WRIVA ${L}: ${DS_J}"
  done
fi

cat <<EOF

Submitted nested capture-budget matrix from ${REPO_ROOT}.
  TRAIN_INCL=${TRAIN_INCL}
  PACK100=${PACK100}
  PACK90=${PACK90}
  PACK75=${PACK75}
  INCLUDE_FSGR=${INCLUDE_FSGR} (default 0 — outside factorial)
  SLURM GPU -A ${SLURM_ACCOUNT} -p ${SLURM_PARTITION}
  SLURM CPU -A ${SLURM_ACCOUNT} -p ${SLURM_PARTITION_CPU}

After jobs complete:
  python wriva_work/scripts/aggregate_nested_budget_tables.py \\
    --pack100 ${PACK100} --pack90 ${PACK90} --pack75 ${PACK75} \\
    --out-dir wriva_work --results-dir results
  # Topology ablation (separate; do NOT subtract vs nested budgets):
  python wriva_work/scripts/aggregate_split_deltas.py
EOF
