#!/bin/bash
# Shared conda activation for Rivanna Slurm jobs.
# Falls back to ~/.conda/envs/<env>/bin when conda.sh is unavailable on GPU nodes.

slurm_resolve_conda_base() {
  if [[ -n "${CONDA_BASE:-}" && -f "${CONDA_BASE}/etc/profile.d/conda.sh" ]]; then
    export CONDA_BASE
    return 0
  fi
  if command -v conda >/dev/null 2>&1; then
    CONDA_BASE="$(conda info --base)"
    export CONDA_BASE
    return 0
  fi
  local candidate
  for candidate in \
    "${HOME}/miniforge3" \
    "${HOME}/anaconda3" \
    "/scratch/${USER:-$(whoami)}/anaconda3" \
    "/sfs/weka/applications/202506_build/software/standard/core/miniforge/24.3.0-py3.11"
  do
    if [[ -f "${candidate}/etc/profile.d/conda.sh" ]]; then
      CONDA_BASE="${candidate}"
      export CONDA_BASE
      return 0
    fi
  done
  return 1
}

slurm_activate_conda() {
  local env_name="${1:-ns2}"
  export PYTHONNOUSERSITE="${PYTHONNOUSERSITE:-1}"

  if slurm_resolve_conda_base; then
    # shellcheck disable=SC1091
    source "${CONDA_BASE}/etc/profile.d/conda.sh"
    conda activate "${env_name}"
    return 0
  fi

  # Direct env path (works when weka miniforge is not mounted on GPU nodes)
  local env_bin="${HOME}/.conda/envs/${env_name}/bin"
  if [[ -x "${env_bin}/python" ]]; then
    export PATH="${env_bin}:${PATH}"
    hash -r
    echo "Activated ${env_name} via ${env_bin} (no conda.sh on this node)"
    return 0
  fi

  echo "Cannot activate conda env '${env_name}'. Tried conda.sh and ${env_bin}." >&2
  return 1
}

slurm_activate_vggt_env() {
  local env_name="${1:-vggt}"
  if slurm_resolve_conda_base; then
    # shellcheck disable=SC1091
    source "${CONDA_BASE}/etc/profile.d/conda.sh"
    conda activate "${env_name}"
    export PYTHONNOUSERSITE="${PYTHONNOUSERSITE:-1}"
    return 0
  fi
  local env_bin="${HOME}/.conda/envs/${env_name}/bin"
  if [[ -x "${env_bin}/python" ]]; then
    export PATH="${env_bin}:${PATH}"
    hash -r
    export PYTHONNOUSERSITE="${PYTHONNOUSERSITE:-1}"
    echo "Activated ${env_name} via ${env_bin}"
    return 0
  fi
  echo "Cannot activate vggt env '${env_name}'." >&2
  return 1
}
