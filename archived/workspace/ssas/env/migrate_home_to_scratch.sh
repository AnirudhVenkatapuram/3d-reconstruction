#!/usr/bin/env bash
# Move or relink heavy $HOME directories to /scratch/$USER (Rivanna).
# Dry-run by default.  Usage:
#   bash ssas/env/migrate_home_to_scratch.sh --dry-run
#   bash ssas/env/migrate_home_to_scratch.sh --execute
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=scratch_paths.sh
source "${SCRIPT_DIR}/scratch_paths.sh"

EXECUTE=0
if [[ "${1:-}" == "--execute" ]]; then
  EXECUTE=1
elif [[ "${1:-}" != "--dry-run" && -n "${1:-}" ]]; then
  echo "Usage: $0 [--dry-run|--execute]" >&2
  exit 1
fi

run() {
  if [[ "${EXECUTE}" -eq 1 ]]; then
    echo "+ $*"
    eval "$@"
  else
    echo "[dry-run] $*"
  fi
}

echo "=== Home disk audit (measured) ==="
cat <<'EOF'
Largest confirmed consumers under $HOME:
  ~/.cache/pip              ~24G   (safe to purge or move)
  ~/.cache/huggingface      ~14G   (move → $HF_HOME on scratch)
  ~/.cache/torch             ~5.5G  (move → $TORCH_HOME on scratch)
  ~/.conda/pkgs               ~37G   (move → $CONDA_PKGS_DIRS on scratch)
  ~/.conda/envs/*             ~74G   (recreate active envs on scratch; see below)
  ~/Physics_Testing           ~20G   (optional move to scratch)
  ~/nerf/data                 ~1.2G  (move to scratch)
  ~/nerf/outputs              ~1.0G  (move to scratch)
  ~/anaconda3                 (very large; legacy if using miniforge on weka)
EOF
echo ""
echo "Scratch root: ${SSAS_SCRATCH_ROOT}"
echo ""

# 1) Cache directories → scratch + symlink
migrate_cache() {
  local name="$1" home_path="$2" scratch_path="$3"
  if [[ ! -d "${home_path}" && ! -L "${home_path}" ]]; then
    return 0
  fi
  if [[ -L "${home_path}" ]]; then
    echo "Already symlink: ${home_path} -> $(readlink "${home_path}")"
    return 0
  fi
  run "mkdir -p '$(dirname "${scratch_path}")'"
  if [[ -d "${scratch_path}" ]]; then
    run "rsync -a '${home_path}/' '${scratch_path}/'"
  else
    run "mv '${home_path}' '${scratch_path}'"
  fi
  run "rm -rf '${home_path}'"
  run "ln -sfn '${scratch_path}' '${home_path}'"
}

migrate_cache pip "${HOME}/.cache/pip" "${PIP_CACHE_DIR}"
migrate_cache huggingface "${HOME}/.cache/huggingface" "${HF_HOME}"
migrate_cache torch "${HOME}/.cache/torch" "${TORCH_HOME}"

# 2) Conda pkgs cache
if [[ -d "${HOME}/.conda/pkgs" && ! -L "${HOME}/.conda/pkgs" ]]; then
  run "mkdir -p '${CONDA_PKGS_DIRS}'"
  run "rsync -a '${HOME}/.conda/pkgs/' '${CONDA_PKGS_DIRS}/'"
  run "rm -rf '${HOME}/.conda/pkgs'"
  run "ln -sfn '${CONDA_PKGS_DIRS}' '${HOME}/.conda/pkgs'"
fi

# 3) nerf heavy dirs
NERF_HOME="${HOME}/nerf"
if [[ -d "${NERF_HOME}" ]]; then
  for sub in data outputs renders slurm_logs; do
    if [[ -d "${NERF_HOME}/${sub}" ]]; then
      dst="${SSAS_SCRATCH_ROOT}/nerf/${sub}"
      migrate_cache "nerf_${sub}" "${NERF_HOME}/${sub}" "${dst}"
    fi
  done
fi

# 4) Register scratch conda dirs via conda config
if [[ "${EXECUTE}" -eq 1 ]]; then
  if command -v conda >/dev/null 2>&1; then
    conda config --add envs_dirs "${CONDA_ENVS_PATH}" 2>/dev/null || true
    conda config --prepend pkgs_dirs "${CONDA_PKGS_DIRS}" 2>/dev/null || true
    echo "Registered scratch conda dirs in conda config"
  fi
else
  echo "[dry-run] conda config --add envs_dirs ${CONDA_ENVS_PATH}"
  echo "[dry-run] conda config --prepend pkgs_dirs ${CONDA_PKGS_DIRS}"
fi

echo ""
echo "=== After migration ==="
echo "1. Add to ~/.bashrc (after conda init):"
echo "   source ${SCRIPT_DIR}/scratch_paths.sh"
echo ""
echo "2. Remove broken partial envs in home (freed ~15G if ssas/ssas-pre failed mid-install):"
echo "   conda env remove -n ssas -y; conda env remove -n ssas-pre -y  # if broken"
echo "   bash ${SCRIPT_DIR}/setup_ssas_envs.sh all   # recreates on scratch"
echo ""
echo "3. Optional quick reclaim without moving:"
echo "   pip cache purge"
echo "   conda clean -a -y"
echo ""
echo "4. If ~/anaconda3 is unused (you use weka miniforge):"
echo "   Confirm with: which conda"
echo "   Then: rm -rf ~/anaconda3   # can free 50GB+ — only if unused!"
