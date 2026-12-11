#!/usr/bin/env bash
# Create SSAS conda environments on Rivanna (idempotent where possible).
# Usage: bash ssas/env/setup_ssas_envs.sh [ssas-pre|mast3r|ssas|all]
#
# IMPORTANT: source ssas/env/scratch_paths.sh first (or add to ~/.bashrc) so
# conda envs and pip caches land on /scratch, not $HOME.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=scratch_paths.sh
source "${SCRIPT_DIR}/scratch_paths.sh"

REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
TARGET="${1:-all}"
CONDA_BASE="${CONDA_BASE:-}"

if [[ -z "${CONDA_BASE}" ]]; then
  if command -v conda >/dev/null 2>&1; then
    CONDA_BASE="$(conda info --base)"
  elif [[ -f "/sfs/weka/applications/202506_build/software/standard/core/miniforge/24.3.0-py3.11/etc/profile.d/conda.sh" ]]; then
    CONDA_BASE="/sfs/weka/applications/202506_build/software/standard/core/miniforge/24.3.0-py3.11"
  else
    echo "Set CONDA_BASE or install conda." >&2
    exit 1
  fi
fi
# shellcheck source=/dev/null
source "${CONDA_BASE}/etc/profile.d/conda.sh"

TORCH_INDEX="${TORCH_INDEX:-https://download.pytorch.org/whl/cu121}"
MODEL_ROOT="${SSAS_MODEL_ROOT:-/scratch/${USER:-qzf7nj}/models}"
MAST3R_SRC="${MAST3R_SRC:-/scratch/${USER:-qzf7nj}/src/mast3r}"

# Path-based envs on scratch; do not use `conda env list | grep name` — a stale
# ~/.conda/envs/<name> would skip create and break activate on CONDA_ENVS_PATH.
env_path() { echo "${CONDA_ENVS_PATH}/$1"; }
env_ready() { [[ -d "$1/conda-meta" && -x "$1/bin/python" ]]; }
ensure_env() {
  local name="$1"
  local path
  path="$(env_path "${name}")"
  mkdir -p "${CONDA_ENVS_PATH}"
  if ! env_ready "${path}"; then
    echo "Creating ${path} ..."
    conda create -p "${path}" python=3.10 pip -y
  fi
}

setup_ssas_pre() {
  ensure_env ssas-pre
  conda activate "$(env_path ssas-pre)"
  pip install --upgrade pip wheel setuptools
  pip install torch torchvision --index-url "${TORCH_INDEX}"
  pip install numpy Pillow tqdm PyYAML einops safetensors huggingface_hub pyproj
  pip install torchmetrics
  pip install -e "${REPO_ROOT}[pre]" --config-settings editable_mode=compat
  mkdir -p "${MODEL_ROOT}/dinov3" "${MODEL_ROOT}/dreamsim"
  echo "ssas-pre ready."
}

setup_mast3r() {
  ensure_env mast3r
  conda activate "$(env_path mast3r)"
  pip install --upgrade pip wheel setuptools
  pip install torch torchvision --index-url "${TORCH_INDEX}"
  if [[ ! -d "${MAST3R_SRC}/.git" ]]; then
    mkdir -p "$(dirname "${MAST3R_SRC}")"
    git clone https://github.com/naver/mast3r "${MAST3R_SRC}" || true
  fi
  if [[ -f "${MAST3R_SRC}/requirements.txt" ]]; then
    pip install -r "${MAST3R_SRC}/requirements.txt" || true
    pip install -e "${MAST3R_SRC}" || true
  fi
  mkdir -p "${MODEL_ROOT}/mast3r"
  echo "mast3r ready (verify MASt3R clone at ${MAST3R_SRC})."
}

setup_ssas_train() {
  ensure_env ssas
  conda activate "$(env_path ssas)"
  # nerfstudio -> fpsample builds with cmake/ninja; stale ~/.local/bin/ninja breaks pip
  export PATH="${CONDA_PREFIX}/bin:${PATH}"
  unset CMAKE_MAKE_PROGRAM NINJA 2>/dev/null || true
  conda install -y -c conda-forge ninja cmake cxx-compiler
  pip install --upgrade pip wheel setuptools scikit-build-core
  pip install torch torchvision --index-url "${TORCH_INDEX}"
  pip install "nerfstudio>=1.1.0" "gsplat>=1.0.0" torchmetrics
  pip install -e "${REPO_ROOT}[train]" --config-settings editable_mode=compat
  echo "ssas train env ready. Run: ns-train ssas --help"
}

case "${TARGET}" in
  ssas-pre) setup_ssas_pre ;;
  mast3r) setup_mast3r ;;
  ssas) setup_ssas_train ;;
  all)
    setup_ssas_pre
    setup_mast3r
    setup_ssas_train
    ;;
  *)
    echo "Usage: $0 [ssas-pre|mast3r|ssas|all]" >&2
    exit 1
    ;;
esac

echo "Done. See ssas/env/ENVIRONMENT.md"
