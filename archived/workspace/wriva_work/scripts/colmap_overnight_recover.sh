#!/usr/bin/env bash
# Recovery overnight controller: attach to an existing healthy SfM job (orphan),
# submit Track B in parallel, then continue Track A train→metrics→DreamSim and
# Track C after A is queued.
#
#   ATTACH_SFM_JOB=17161742 bash wriva_work/scripts/colmap_overnight_recover.sh
#
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
: "${USER:=$(whoami)}"
PACK="${PACK:-/scratch/${USER}/wriva/wriva_work_exports/t02_v01_s00_input_locked_v2_100}"
LABEL="${LABEL:-100pct}"
STATE_JSON="${STATE_JSON:-${REPO_ROOT}/wriva_work/COLMAP_OVERNIGHT_STATE.json}"
JOBS_MD="${JOBS_MD:-${REPO_ROOT}/wriva_work/COLMAP_OVERNIGHT_JOBS.md}"
ATTACH_SFM_JOB="${ATTACH_SFM_JOB:-}"
SUBMIT_TRAIN_INCL="${SUBMIT_TRAIN_INCL:-1}"
SUBMIT_INTERLEAVED_LAST="${SUBMIT_INTERLEAVED_LAST:-1}"
WATCH_TRAIN_CHAIN="${WATCH_TRAIN_CHAIN:-1}"
MAX_FRESH_ATTEMPTS="${MAX_FRESH_ATTEMPTS:-3}"

# shellcheck source=colmap_overnight_recipes.sh
source "${SCRIPT_DIR}/colmap_overnight_recipes.sh"

mkdir -p "${REPO_ROOT}/slurm_logs" "${REPO_ROOT}/wriva_work"
cd "${REPO_ROOT}"

colmap_recipe_append_jobs_md "RECOVER controller started on $(hostname). ATTACH_SFM_JOB=${ATTACH_SFM_JOB:-<none>}"

train_incl_submitted=0
if [[ "${SUBMIT_TRAIN_INCL}" == "1" ]]; then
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
fi

sfm_ok=0
SFM_JID="${ATTACH_SFM_JOB}"

if [[ -n "${SFM_JID}" ]]; then
  colmap_recipe_append_jobs_md "Attaching to existing SfM job ${SFM_JID}"
  colmap_recipe_write_state "sfm_attach" "${SFM_JID}" "sfm"
  set +e
  bash "${SCRIPT_DIR}/watch_slurm_chain.sh" "${STATE_JSON}"
  watch_rc=$?
  set -e
  if [[ "${watch_rc}" -eq 0 ]]; then
    set +e
    colmap_recipe_qc_pass
    qc_rc=$?
    set -e
    if [[ "${qc_rc}" -eq 0 ]]; then
      sfm_ok=1
      colmap_recipe_append_jobs_md "Attached SfM ${SFM_JID} COMPLETED + QC PASS."
    else
      colmap_recipe_append_jobs_md "Attached SfM ${SFM_JID} completed but QC FAILED."
    fi
  else
    colmap_recipe_append_jobs_md "Attached SfM ${SFM_JID} FAILED (rc=${watch_rc})."
  fi
fi

# Fresh attempts if attach missing/failed
attempt=0
ATTEMPT_SIZES=(1600 2000 2400)
while [[ "${sfm_ok}" -ne 1 && "${attempt}" -lt "${MAX_FRESH_ATTEMPTS}" ]]; do
  attempt=$((attempt + 1))
  size="${ATTEMPT_SIZES[$((attempt - 1))]:-2400}"
  colmap_recipe_append_jobs_md "Fresh SfM attempt ${attempt}/${MAX_FRESH_ATTEMPTS} max_image_size=${size}"
  export MAX_IMAGE_SIZE="${size}"
  SFM_JID="$(colmap_recipe_submit_sfm 1 0)"
  colmap_recipe_write_state "sfm_attempt_${attempt}" "${SFM_JID}" "sfm"
  set +e
  bash "${SCRIPT_DIR}/watch_slurm_chain.sh" "${STATE_JSON}"
  watch_rc=$?
  set -e
  if [[ "${watch_rc}" -ne 0 ]]; then
    colmap_recipe_append_jobs_md "SfM ${SFM_JID} FAILED (rc=${watch_rc})"
    continue
  fi
  set +e
  colmap_recipe_qc_pass
  qc_rc=$?
  set -e
  if [[ "${qc_rc}" -ne 0 ]]; then
    colmap_recipe_append_jobs_md "QC FAILED for ${SFM_JID}"
    continue
  fi
  sfm_ok=1
  colmap_recipe_append_jobs_md "QC PASSED on SfM ${SFM_JID}"
done

if [[ "${sfm_ok}" -ne 1 ]]; then
  colmap_recipe_append_jobs_md "Giving up: no QC-passing SfM."
  if [[ "${SUBMIT_INTERLEAVED_LAST}" == "1" && "${train_incl_submitted}" -eq 1 ]]; then
    bash "${SCRIPT_DIR}/submit_interleaved_matrix.sh" || true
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

if [[ "${SUBMIT_INTERLEAVED_LAST}" == "1" ]]; then
  colmap_recipe_append_jobs_md "Submitting Track C interleaved matrix (last)..."
  bash "${SCRIPT_DIR}/submit_interleaved_matrix.sh" || \
    colmap_recipe_append_jobs_md "WARN: interleaved submit returned non-zero"
fi

if [[ "${WATCH_TRAIN_CHAIN}" == "1" ]]; then
  set +e
  bash "${SCRIPT_DIR}/watch_slurm_chain.sh" "${STATE_JSON}"
  watch_rc=$?
  set -e
  if [[ "${watch_rc}" -ne 0 ]]; then
    colmap_recipe_append_jobs_md "Train/metrics/DreamSim FAILED (rc=${watch_rc})"
    exit 1
  fi
  colmap_recipe_append_jobs_md "Track A train/metrics/DreamSim COMPLETED."
fi

colmap_recipe_append_jobs_md "RECOVER controller finished successfully."
echo "Done. See ${JOBS_MD}"
