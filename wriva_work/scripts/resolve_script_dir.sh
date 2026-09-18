#!/bin/bash
# Resolve wriva_work/scripts when Slurm copies the job script to spool.
# Prefer an explicit SCRIPT_DIR / NERF_ROOT, then SLURM_SUBMIT_DIR, then BASH_SOURCE.
resolve_wriva_script_dir() {
  if [[ -n "${SCRIPT_DIR:-}" && -f "${SCRIPT_DIR}/slurm_common.sh" ]]; then
    return 0
  fi
  if [[ -n "${SLURM_SUBMIT_DIR:-}" && -d "${SLURM_SUBMIT_DIR}/wriva_work/scripts" ]]; then
    SCRIPT_DIR="${SLURM_SUBMIT_DIR}/wriva_work/scripts"
  elif [[ -n "${NERF_ROOT:-}" && -d "${NERF_ROOT}/wriva_work/scripts" ]]; then
    SCRIPT_DIR="${NERF_ROOT}/wriva_work/scripts"
  else
    SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[1]:-${BASH_SOURCE[0]}}")" 2>/dev/null && pwd)" || SCRIPT_DIR=""
  fi
  if [[ -z "${SCRIPT_DIR}" || ! -f "${SCRIPT_DIR}/slurm_common.sh" ]]; then
    echo "Cannot resolve wriva_work/scripts (set SCRIPT_DIR or NERF_ROOT, sbatch from repo root)." >&2
    return 1
  fi
  export SCRIPT_DIR
  return 0
}
