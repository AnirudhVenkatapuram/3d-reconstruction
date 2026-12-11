#!/bin/bash
#SBATCH -A spinquest_standard
#SBATCH -p gpu
#SBATCH --gres=gpu:1
#SBATCH -c 4
#SBATCH -t 8:00:00
#SBATCH -J vggt_3dgs
#SBATCH -o slurm_logs/%x_%j.out
#SBATCH -e slurm_logs/%x_%j.err
#SBATCH --mem=64G
#
# Train 3D Gaussian Splatting (splatfacto) on VGGT's COLMAP output,
# then render a flythrough MP4 using the NeRF camera path.
#
#   SCENE_DIR=/scratch/$USER/wriva/vggt_bundles/100pct \
#   NERF_PACK=/scratch/$USER/wriva/wriva_work_exports/t02_v01_s00_input \
#   sbatch this_script.slurm

set -euo pipefail

: "${USER:=$(whoami)}"
SCENE_DIR="${SCENE_DIR:-/scratch/${USER}/wriva/vggt_bundles/100pct}"
NERF_PACK="${NERF_PACK:-/scratch/${USER}/wriva/wriva_work_exports/t02_v01_s00_input}"
MAX_ITER="${MAX_ITER:-30000}"
CONDA_ENV="${CONDA_ENV:-ns2}"
CONDA_BASE="${CONDA_BASE:-}"
PYTHONNOUSERSITE="${PYTHONNOUSERSITE:-1}"
DOWNSCALE="${DOWNSCALE:-2}"
SCRIPT_DIR="/home/qzf7nj/nerf/wriva_work/scripts"

echo "=== Job ${SLURM_JOB_ID:-local} host=$(hostname) date=$(date -Is) ==="
echo "SCENE_DIR=${SCENE_DIR} NERF_PACK=${NERF_PACK} MAX_ITER=${MAX_ITER}"

if [[ ! -d "${SCENE_DIR}/sparse" ]]; then
  echo "Missing ${SCENE_DIR}/sparse — run VGGT inference first." >&2
  exit 1
fi

# --- Step 1: Symlink VGGT output into nerfstudio COLMAP layout ---
COLMAP_DIR="${SCENE_DIR}/colmap"
mkdir -p "${COLMAP_DIR}/sparse/0"
for f in cameras.bin images.bin points3D.bin; do
  ln -sf "${SCENE_DIR}/sparse/${f}" "${COLMAP_DIR}/sparse/0/${f}"
done
if [[ -L "${COLMAP_DIR}/images" ]]; then
  rm "${COLMAP_DIR}/images"
fi
ln -sfn "${SCENE_DIR}/images" "${COLMAP_DIR}/images"
echo "Symlinked COLMAP layout at ${COLMAP_DIR}"

# --- Conda activation ---
if [[ -z "${CONDA_BASE}" ]]; then
  if command -v conda >/dev/null 2>&1; then
    CONDA_BASE="$(conda info --base)"
  elif [[ -f "${HOME}/miniforge3/etc/profile.d/conda.sh" ]]; then
    CONDA_BASE="${HOME}/miniforge3"
  elif [[ -f "${HOME}/.conda/etc/profile.d/conda.sh" ]]; then
    CONDA_BASE="${HOME}/.conda"
  elif [[ -f "/sfs/weka/applications/202506_build/software/standard/core/miniforge/24.3.0-py3.11/etc/profile.d/conda.sh" ]]; then
    CONDA_BASE="/sfs/weka/applications/202506_build/software/standard/core/miniforge/24.3.0-py3.11"
  else
    echo "CONDA_BASE not set and conda not found." >&2
    exit 1
  fi
fi

source "${CONDA_BASE}/etc/profile.d/conda.sh"
conda activate "${CONDA_ENV}"
echo "conda: ${CONDA_BASE} env=${CONDA_ENV}"
export PYTHONNOUSERSITE

# Load GCC >= 9 (system default is 8.5) and CUDA toolkit for gsplat JIT compilation
module load gcc/11.4.0
module load cuda/12.4.1

# --- Step 2: Train splatfacto ---
echo "Training splatfacto (${MAX_ITER} iters, downscale=${DOWNSCALE})"
echo y | ns-train splatfacto \
  --max-num-iterations "${MAX_ITER}" \
  --viewer.quit-on-train-completion True \
  --output-dir "${SCENE_DIR}/gs_outputs" \
  colmap --data "${COLMAP_DIR}" \
  --downscale-factor "${DOWNSCALE}" \
  --colmap-path sparse/0 \
  --images-path images

# --- Step 3: Find config and render flythrough ---
CONFIG="$(find "${SCENE_DIR}/gs_outputs" -name config.yml 2>/dev/null | sort | tail -1)"
if [[ -z "${CONFIG}" || ! -f "${CONFIG}" ]]; then
  echo "No config.yml under ${SCENE_DIR}/gs_outputs — cannot render flythrough." >&2
  exit 2
fi
echo "Using config: ${CONFIG}"

CAMERA_PATH="${NERF_PACK}/camera_line_path.json"
if [[ ! -f "${CAMERA_PATH}" ]]; then
  echo "Building camera line path..."
  python "${SCRIPT_DIR}/render/build_line_camera_path.py" \
    "${NERF_PACK}/transforms.json" \
    -o "${CAMERA_PATH}" \
    --start-i 0 --end-i -1 --steps 120 --seconds 6
fi

OUT_MP4="${SCENE_DIR}/vggt_3dgs_flythrough_${SLURM_JOB_ID:-manual}.mp4"
mkdir -p "$(dirname "${OUT_MP4}")"

echo "Rendering flythrough MP4..."
ns-render camera-path \
  --load-config "${CONFIG}" \
  --camera-path-filename "${CAMERA_PATH}" \
  --output-path "${OUT_MP4}" \
  --rendered-output-names rgb

echo "Done. MP4: ${OUT_MP4}"
