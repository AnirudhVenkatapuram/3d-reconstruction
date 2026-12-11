#!/usr/bin/env bash
# Overnight COLMAP debug controller for Rivanna login node.
#
# Fresh SfM → QC gate → train → metrics → OpenCLIP DreamSim.
# On QC / job failure, retries with escalating max-image-size then stops.
#
# Track B (train-includes-test) is submitted as soon as the controller starts
# (does not wait on Track A success). Track C (interleaved) is submitted only
# after Track A train/metrics/DreamSim jobs are queued and Track B has been
# submitted.
#
#   cd /home/qzf7nj/nerf
#   nohup bash wriva_work/scripts/colmap_overnight_controller.sh \
#     > wriva_work/COLMAP_OVERNIGHT_CONTROLLER.log 2>&1 &
#
# Or in tmux:
#   bash wriva_work/scripts/colmap_overnight_controller.sh
#
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
: "${USER:=$(whoami)}"
PACK="${PACK:-/scratch/${USER}/wriva/wriva_work_exports/t02_v01_s00_input_locked_v2_100}"
LABEL="${LABEL:-100pct}"
STATE_JSON="${STATE_JSON:-${REPO_ROOT}/wriva_work/COLMAP_OVERNIGHT_STATE.json}"
JOBS_MD="${JOBS_MD:-${REPO_ROOT}/wriva_work/COLMAP_OVERNIGHT_JOBS.md}"
MAX_ATTEMPTS="${MAX_ATTEMPTS:-4}"
SUBMIT_TRAIN_INCL="${SUBMIT_TRAIN_INCL:-1}"
SUBMIT_INTERLEAVED_LAST="${SUBMIT_INTERLEAVED_LAST:-1}"
WATCH_TRAIN_CHAIN="${WATCH_TRAIN_CHAIN:-1}"

# shellcheck source=colmap_overnight_recipes.sh
source "${SCRIPT_DIR}/colmap_overnight_recipes.sh"

mkdir -p "${REPO_ROOT}/slurm_logs" "${REPO_ROOT}/wriva_work"
cd "${REPO_ROOT}"

if [[ ! -f "${JOBS_MD}" ]]; then
  cat > "${JOBS_MD}" <<EOF
# COLMAP overnight jobs

Started: $(date -Is)
PACK=${PACK}
LABEL=${LABEL}
EOF
fi

colmap_recipe_append_jobs_md "Controller started on $(hostname). MAX_ATTEMPTS=${MAX_ATTEMPTS}"

# Track B first (parallel with Track A; does not wait on COLMAP QC success)
train_incl_submitted=0
if [[ "${SUBMIT_TRAIN_INCL}" == "1" ]]; then
  if [[ -f "${SCRIPT_DIR}/submit_train_incl_test_matrix.sh" ]]; then
    colmap_recipe_append_jobs_md "Submitting Track B train-includes-test matrix (parallel)..."
    set +e
    bash "${SCRIPT_DIR}/submit_train_incl_test_matrix.sh"
    b_rc=$?
    set -e
    if [[ "${b_rc}" -eq 0 ]]; then
      train_incl_submitted=1
      colmap_recipe_append_jobs_md "Track B submit finished (rc=0)."
    else
      colmap_recipe_append_jobs_md "WARN: train-incl-test submit returned ${b_rc}"
    fi
  else
    colmap_recipe_append_jobs_md "WARN: submit_train_incl_test_matrix.sh missing; skip Track B"
  fi
fi

# Attempt ladder: escalate feature image size if registration is thin.
ATTEMPT_SIZES=(1600 2000 2400 3200)

attempt=0
sfm_ok=0
while (( attempt < MAX_ATTEMPTS )); do
  attempt=$((attempt + 1))
  size="${ATTEMPT_SIZES[$((attempt - 1))]:-3200}"
  colmap_recipe_append_jobs_md "Attempt ${attempt}/${MAX_ATTEMPTS}: FORCE_FRESH SfM max_image_size=${size}"

  export MAX_IMAGE_SIZE="${size}"
  SFM_JID="$(colmap_recipe_submit_sfm 1 0)"
  colmap_recipe_write_state "sfm_attempt_${attempt}" "${SFM_JID}" "sfm"
  colmap_recipe_append_jobs_md "Submitted SfM job ${SFM_JID}"

  set +e
  bash "${SCRIPT_DIR}/watch_slurm_chain.sh" "${STATE_JSON}"
  watch_rc=$?
  set -e

  if [[ "${watch_rc}" -ne 0 ]]; then
    colmap_recipe_append_jobs_md "SfM job ${SFM_JID} FAILED (rc=${watch_rc}). See slurm_logs/colmap_locked_${SFM_JID}.*"
    continue
  fi

  set +e
  colmap_recipe_qc_pass
  qc_rc=$?
  set -e
  if [[ "${qc_rc}" -ne 0 ]]; then
    colmap_recipe_append_jobs_md "QC FAILED for attempt ${attempt}. Retrying with larger max_image_size."
    continue
  fi

  colmap_recipe_append_jobs_md "QC PASSED on attempt ${attempt} (SfM ${SFM_JID})."
  sfm_ok=1
  break
done

if [[ "${sfm_ok}" -ne 1 ]]; then
  colmap_recipe_append_jobs_md "Giving up: COLMAP QC never passed after ${MAX_ATTEMPTS} attempts."
  # Still allow Track C if B was submitted and operator wants interleaved regardless.
  if [[ "${SUBMIT_INTERLEAVED_LAST}" == "1" && "${train_incl_submitted}" -eq 1 ]]; then
    colmap_recipe_append_jobs_md "Track A failed QC; submitting Track C interleaved anyway (A+B queued / B done)."
    bash "${SCRIPT_DIR}/submit_interleaved_matrix.sh" || \
      colmap_recipe_append_jobs_md "WARN: interleaved submit returned non-zero"
  fi
  exit 1
fi

TRAIN_JID="$(colmap_recipe_submit_train)"
MET_JID="$(colmap_recipe_submit_metrics "${TRAIN_JID}")"
DS_JID="$(colmap_recipe_submit_dreamsim "${MET_JID}")"
colmap_recipe_write_state "train_metrics_dreamsim" \
  "${TRAIN_JID}" "train" \
  "${MET_JID}" "metrics" \
  "${DS_JID}" "dreamsim"
colmap_recipe_append_jobs_md "Submitted train=${TRAIN_JID} metrics=${MET_JID} dreamsim=${DS_JID}"

# Track C last: only after A train chain is queued and B was submitted (or B disabled).
if [[ "${SUBMIT_INTERLEAVED_LAST}" == "1" ]]; then
  if [[ "${SUBMIT_TRAIN_INCL}" == "1" && "${train_incl_submitted}" -ne 1 ]]; then
    colmap_recipe_append_jobs_md "WARN: Track B did not submit cleanly; still submitting Track C as planned last stage."
  fi
  if [[ -f "${SCRIPT_DIR}/submit_interleaved_matrix.sh" ]]; then
    colmap_recipe_append_jobs_md "Submitting Track C interleaved matrix (last)..."
    bash "${SCRIPT_DIR}/submit_interleaved_matrix.sh" || \
      colmap_recipe_append_jobs_md "WARN: interleaved submit returned non-zero"
  else
    colmap_recipe_append_jobs_md "WARN: submit_interleaved_matrix.sh missing; skip Track C"
  fi
fi

if [[ "${WATCH_TRAIN_CHAIN}" == "1" ]]; then
  set +e
  bash "${SCRIPT_DIR}/watch_slurm_chain.sh" "${STATE_JSON}"
  watch_rc=$?
  set -e
  if [[ "${watch_rc}" -ne 0 ]]; then
    colmap_recipe_append_jobs_md "Train/metrics/DreamSim chain FAILED (rc=${watch_rc})."
    exit 1
  fi
  colmap_recipe_append_jobs_md "Track A COLMAP train/metrics/DreamSim COMPLETED."
else
  colmap_recipe_append_jobs_md "WATCH_TRAIN_CHAIN=0; not waiting on train/metrics/DreamSim."
fi

colmap_recipe_append_jobs_md "Controller finished successfully."
echo "Done. See ${JOBS_MD}"
