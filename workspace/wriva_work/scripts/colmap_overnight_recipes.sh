#!/usr/bin/env bash
# Ordered COLMAP overnight recipe helpers.
# Sourced by colmap_overnight_controller.sh — not meant to be run alone.
#
# Expects: SCRIPT_DIR, REPO_ROOT, PACK, LABEL, STATE_JSON, JOBS_MD

# Prefer ns2 python (Rivanna system python3 is 3.6).
# shellcheck source=resolve_ns2_python.sh
source "${SCRIPT_DIR}/resolve_ns2_python.sh"
resolve_ns2_python || true
: "${NS2_PYTHON:=python3}"

colmap_recipe_submit_sfm() {
  local force_fresh="${1:-1}"
  local include_eval="${2:-0}"
  mkdir -p "${REPO_ROOT}/slurm_logs"
  cd "${REPO_ROOT}"
  local jid
  jid="$(sbatch --parsable \
    --export=PACK="${PACK}",LABEL="${LABEL}",FORCE_FRESH="${force_fresh}",SKIP_TRAIN_IF_SPARSE=0,INCLUDE_EVAL_IN_SFM="${include_eval}",REQUIRE_QC_PASS=1 \
    "${SCRIPT_DIR}/sbatch_colmap_locked_v2_sfm.slurm")"
  echo "${jid}"
}

colmap_recipe_submit_train() {
  mkdir -p "${REPO_ROOT}/slurm_logs"
  cd "${REPO_ROOT}"
  local jid
  jid="$(sbatch --parsable \
    --export=PACK="${PACK}",LABEL="${LABEL}" \
    "${SCRIPT_DIR}/sbatch_colmap_locked_v2_train.slurm")"
  echo "${jid}"
}

colmap_recipe_submit_metrics() {
  local dep="${1:-}"
  mkdir -p "${REPO_ROOT}/slurm_logs"
  cd "${REPO_ROOT}"
  local args=(--parsable --export=PACK="${PACK}",LABEL="${LABEL}")
  if [[ -n "${dep}" ]]; then
    args+=(--dependency="afterok:${dep}")
  fi
  local jid
  jid="$(sbatch "${args[@]}" "${SCRIPT_DIR}/sbatch_colmap_locked_v2_metrics.slurm")"
  echo "${jid}"
}

colmap_recipe_submit_dreamsim() {
  local dep="${1:-}"
  mkdir -p "${REPO_ROOT}/slurm_logs"
  cd "${REPO_ROOT}"
  local args=(
    --parsable
    --export=PACK100="${PACK}",MET_DIR="${PACK}/metrics_eval_locked_v2_explicit_split",DREAMSIM_TYPE=open_clip_vitb32
  )
  if [[ -n "${dep}" ]]; then
    args+=(--dependency="afterok:${dep}")
  fi
  local jid
  jid="$(sbatch "${args[@]}" "${SCRIPT_DIR}/sbatch_dreamsim_7row.slurm")"
  echo "${jid}"
}

colmap_recipe_write_state() {
  local name="$1"
  shift
  "${NS2_PYTHON}" - "${STATE_JSON}" "${name}" "$@" <<'PY'
import json, sys
from pathlib import Path
path = Path(sys.argv[1])
name = sys.argv[2]
jobs = []
for i in range(3, len(sys.argv), 2):
    jobs.append({"id": sys.argv[i], "name": sys.argv[i + 1], "required": True})
state = {
    "stage": name,
    "jobs": jobs,
    "poll_seconds": 120,
}
path.parent.mkdir(parents=True, exist_ok=True)
path.write_text(json.dumps(state, indent=2) + "\n")
print(f"Wrote {path} stage={name} jobs={jobs}")
PY
}

colmap_recipe_append_jobs_md() {
  local msg="$1"
  {
    echo ""
    echo "### $(date -Is)"
    echo "${msg}"
  } >> "${JOBS_MD}"
}

colmap_recipe_qc_pass() {
  local qc="${PACK}/pose_exports/colmap_${LABEL}/colmap_pose_qc.json"
  if [[ ! -f "${qc}" ]]; then
    echo "Missing QC file ${qc}" >&2
    return 1
  fi
  "${NS2_PYTHON}" - "${qc}" <<'PY'
import json, sys
qc = json.load(open(sys.argv[1]))
print(json.dumps(qc, indent=2))
sys.exit(0 if qc.get("pass") else 1)
PY
}
