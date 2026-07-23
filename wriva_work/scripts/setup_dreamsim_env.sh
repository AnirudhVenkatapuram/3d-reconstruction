#!/usr/bin/env bash
# Create a dedicated DreamSim conda env (not ns2) with weights on scratch.
#
#   source ~/nerf/ssas/env/scratch_paths.sh   # optional; sets CONDA_ENVS_PATH
#   bash wriva_work/scripts/setup_dreamsim_env.sh
#
set -euo pipefail

: "${USER:=$(whoami)}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=/dev/null
source "${SCRIPT_DIR}/resolve_conda_base.sh"
# shellcheck source=/dev/null
source "${CONDA_BASE}/etc/profile.d/conda.sh"

if [[ -f "${HOME}/nerf/ssas/env/scratch_paths.sh" ]]; then
  # shellcheck source=/dev/null
  source "${HOME}/nerf/ssas/env/scratch_paths.sh"
fi

ENV_NAME="${DREAMSIM_ENV_NAME:-dreamsim}"
MODEL_ROOT="${SSAS_MODEL_ROOT:-/scratch/${USER}/models}"
DREAMSIM_CACHE="${MODEL_ROOT}/dreamsim"
mkdir -p "${DREAMSIM_CACHE}" "${CONDA_ENVS_PATH:-/scratch/${USER}/conda/envs}" "${PIP_CACHE_DIR:-/scratch/${USER}/cache/pip}"

export PIP_CACHE_DIR="${PIP_CACHE_DIR:-/scratch/${USER}/cache/pip}"
export HF_HOME="${HF_HOME:-/scratch/${USER}/cache/huggingface}"
export TORCH_HOME="${TORCH_HOME:-/scratch/${USER}/cache/torch}"
export DREAMSIM_CACHE_DIR="${DREAMSIM_CACHE}"

echo "Creating conda env: ${ENV_NAME}"
echo "  CONDA_BASE=${CONDA_BASE}"
echo "  CONDA_ENVS_PATH=${CONDA_ENVS_PATH:-<default>}"
echo "  DREAMSIM_CACHE=${DREAMSIM_CACHE}"

if conda env list | awk '{print $1}' | grep -qx "${ENV_NAME}"; then
  echo "Env ${ENV_NAME} already exists; updating packages."
else
  conda create -y -n "${ENV_NAME}" python=3.11 pip
fi

conda activate "${ENV_NAME}"
python -m pip install -U pip
# Torch CUDA wheel matching Rivanna cuda/12.4 jobs; DreamSim pulls the rest.
python -m pip install --index-url https://download.pytorch.org/whl/cu124 \
  torch torchvision
python -m pip install "dreamsim==0.2.1" pillow tqdm
# Record pin for reproducibility (WRIVA/ULTRRA Table 1 protocol uses 0.2.1 + open_clip_vitb32).
printf '%s\n' 'dreamsim==0.2.1' > "${SCRIPT_DIR}/requirements_dreamsim.txt"

python - <<'PY'
import os
from pathlib import Path
cache = Path(os.environ.get("DREAMSIM_CACHE_DIR", "."))
cache.mkdir(parents=True, exist_ok=True)
import dreamsim as dreamsim_pkg
from dreamsim import dreamsim
print(f"dreamsim version={getattr(dreamsim_pkg, '__version__', 'unknown')}")
print(f"Preloading DreamSim weights into {cache} ...")
# Default ensemble + WRIVA/ULTRRA single-branch OpenCLIP.
for ds_type in ("ensemble", "open_clip_vitb32"):
    print(f"  loading dreamsim_type={ds_type}")
    model, preprocess = dreamsim(
        pretrained=True, dreamsim_type=ds_type, device="cpu", cache_dir=str(cache)
    )
    print("  OK:", type(model).__name__)
PY

echo "Done. Activate with: conda activate ${ENV_NAME}"
echo "Pinned: dreamsim==0.2.1 (record type open_clip_vitb32 for WRIVA protocol)"
echo "Weights cache: ${DREAMSIM_CACHE}"
