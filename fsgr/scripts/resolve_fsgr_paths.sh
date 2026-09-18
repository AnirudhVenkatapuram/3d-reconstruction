#!/usr/bin/env bash
# Fix SCRIPT_DIR for FSGR Slurm jobs (Slurm spool copies break dirname(BASH_SOURCE)).
# Prefer NERF_ROOT / SLURM_SUBMIT_DIR pointing at jhapl-nerf repo root.
resolve_fsgr_paths() {
  if [[ -n "${NERF_ROOT:-}" && -d "${NERF_ROOT}/wriva_work/scripts" ]]; then
    REPO_ROOT="${NERF_ROOT}"
  elif [[ -n "${SLURM_SUBMIT_DIR:-}" && -d "${SLURM_SUBMIT_DIR}/wriva_work/scripts" ]]; then
    REPO_ROOT="${SLURM_SUBMIT_DIR}"
  elif [[ -n "${SLURM_SUBMIT_DIR:-}" && -d "${SLURM_SUBMIT_DIR}/fsgr/scripts" ]]; then
    REPO_ROOT="${SLURM_SUBMIT_DIR}"
  else
    local here
    here="$(cd "$(dirname "${BASH_SOURCE[1]:-${BASH_SOURCE[0]}}")" 2>/dev/null && pwd)" || here=""
    if [[ -n "${here}" && -d "${here}/../wriva_work/scripts" ]]; then
      REPO_ROOT="$(cd "${here}/.." && pwd)"
    elif [[ -n "${here}" && -d "${here}/../../wriva_work/scripts" ]]; then
      REPO_ROOT="$(cd "${here}/../.." && pwd)"
    else
      REPO_ROOT="${HOME}/nerf/github/jhapl-nerf"
    fi
  fi
  export REPO_ROOT
  export WRIVA_SCRIPTS="${REPO_ROOT}/wriva_work/scripts"
  if [[ ! -f "${WRIVA_SCRIPTS}/slurm_common.sh" ]]; then
    echo "Cannot find slurm_common.sh under ${WRIVA_SCRIPTS} (set NERF_ROOT)." >&2
    return 1
  fi
  return 0
}
