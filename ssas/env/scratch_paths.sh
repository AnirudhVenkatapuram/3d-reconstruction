#!/usr/bin/env bash
# Source this before conda/pip installs or Slurm jobs to keep heavy artifacts on scratch.
#   source /path/to/nerf/ssas/env/scratch_paths.sh
: "${USER:=$(whoami)}"
export SSAS_SCRATCH_ROOT="${SSAS_SCRATCH_ROOT:-/scratch/${USER}}"
export SSAS_MODEL_ROOT="${SSAS_MODEL_ROOT:-${SSAS_SCRATCH_ROOT}/models}"
export MAST3R_SRC="${MAST3R_SRC:-${SSAS_SCRATCH_ROOT}/src/mast3r}"
export VGGT_PATH="${VGGT_PATH:-${SSAS_SCRATCH_ROOT}/vggt}"

# Caches (pip/torch/huggingface) — avoids filling $HOME/.cache
export PIP_CACHE_DIR="${PIP_CACHE_DIR:-${SSAS_SCRATCH_ROOT}/cache/pip}"
export HF_HOME="${HF_HOME:-${SSAS_SCRATCH_ROOT}/cache/huggingface}"
export HUGGINGFACE_HUB_CACHE="${HUGGINGFACE_HUB_CACHE:-${HF_HOME}/hub}"
export TORCH_HOME="${TORCH_HOME:-${SSAS_SCRATCH_ROOT}/cache/torch}"
export XDG_CACHE_HOME="${XDG_CACHE_HOME:-${SSAS_SCRATCH_ROOT}/cache/xdg}"

# Conda envs + package cache on scratch (see migrate_home_to_scratch.sh)
export CONDA_ENVS_PATH="${CONDA_ENVS_PATH:-${SSAS_SCRATCH_ROOT}/conda/envs}"
export CONDA_PKGS_DIRS="${CONDA_PKGS_DIRS:-${SSAS_SCRATCH_ROOT}/conda/pkgs}"

# Nerf repo: prefer scratch clone if present
if [[ -d "${SSAS_SCRATCH_ROOT}/nerf" ]]; then
  export NERF_ROOT="${NERF_ROOT:-${SSAS_SCRATCH_ROOT}/nerf}"
else
  export NERF_ROOT="${NERF_ROOT:-${HOME}/nerf}"
fi

# WRIVA data always on scratch
export WRIVA_EXPORTS="${WRIVA_EXPORTS:-${SSAS_SCRATCH_ROOT}/wriva/wriva_work_exports}"
export WRIVA_TIER1="${WRIVA_TIER1:-${SSAS_SCRATCH_ROOT}/wriva/tier1}"

mkdir -p "${PIP_CACHE_DIR}" "${HF_HOME}" "${TORCH_HOME}" "${CONDA_ENVS_PATH}" "${CONDA_PKGS_DIRS}" "${SSAS_MODEL_ROOT}"
