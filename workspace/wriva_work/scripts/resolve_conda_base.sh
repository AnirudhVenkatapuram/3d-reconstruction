#!/usr/bin/env bash
# Resolve Rivanna miniforge CONDA_BASE. Source from Slurm scripts:
#   source "${SCRIPT_DIR}/resolve_conda_base.sh"
# Leaves CONDA_BASE set; does not activate an env.
set -euo pipefail

# Helper: activate an env by name with fallback to ~/.conda/envs and /scratch envs.
conda_activate_robust() {
  local env_name="$1"
  if conda activate "${env_name}" 2>/dev/null; then
    return 0
  fi
  local user_env="${HOME}/.conda/envs/${env_name}"
  if [[ -d "${user_env}" ]] && conda activate "${user_env}" 2>/dev/null; then
    return 0
  fi
  local scratch_env="/scratch/${USER:-$(whoami)}/conda/envs/${env_name}"
  if [[ -d "${scratch_env}" ]] && conda activate "${scratch_env}" 2>/dev/null; then
    return 0
  fi
  echo "Could not activate conda env '${env_name}' (tried name, ${user_env}, ${scratch_env})" >&2
  return 1
}

if [[ -n "${CONDA_BASE:-}" && -f "${CONDA_BASE}/etc/profile.d/conda.sh" ]]; then
  export CONDA_BASE
  return 0 2>/dev/null || exit 0
fi

if command -v conda >/dev/null 2>&1; then
  CONDA_BASE="$(conda info --base)"
elif [[ -f "/sfs/weka/applications/202606_build/software/standard/core/miniforge/24.3.0-py3.11/etc/profile.d/conda.sh" ]]; then
  CONDA_BASE="/sfs/weka/applications/202606_build/software/standard/core/miniforge/24.3.0-py3.11"
elif [[ -f "/sfs/weka/applications/202506_build/software/standard/core/miniforge/24.3.0-py3.11/etc/profile.d/conda.sh" ]]; then
  CONDA_BASE="/sfs/weka/applications/202506_build/software/standard/core/miniforge/24.3.0-py3.11"
else
  module load miniforge/24.3.0-py3.11 2>/dev/null || true
  if command -v conda >/dev/null 2>&1; then
    CONDA_BASE="$(conda info --base)"
  else
    echo "CONDA_BASE not set and conda not found." >&2
    exit 1
  fi
fi
export CONDA_BASE
