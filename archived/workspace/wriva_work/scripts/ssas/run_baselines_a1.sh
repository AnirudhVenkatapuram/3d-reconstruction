#!/usr/bin/env bash
# Submit baseline jobs for A1 pack (manual CONFIG paths after train).
#   export PACK=/scratch/$USER/wriva/wriva_work_exports/t04_v01_s02_input
#   bash wriva_work/scripts/ssas/run_baselines_a1.sh
set -euo pipefail
: "${USER:=$(whoami)}"
PACK="${PACK:-/scratch/${USER}/wriva/wriva_work_exports/t04_v01_s02_input}"
NERF_ROOT="${NERF_ROOT:-/home/qzf7nj/nerf}"
export NERF_PACK="${PACK}"

echo "Ensure pack has transforms_train/test and images_4 before submitting."
echo "PACK=${PACK}"

if command -v sbatch >/dev/null 2>&1; then
  sbatch --export=ALL,NERF_PACK="${PACK}",OUTPUT_TAG=gs_a1_baseline \
    "${NERF_ROOT}/wriva_work/scripts/sbatch_splatfacto_locked_v2.slurm"
  sbatch --export=ALL,NERF_PACK="${PACK}",OUTPUT_TAG=fsgr_a1_baseline \
    "${NERF_ROOT}/fsgr/scripts/sbatch_fsgr_locked_v2.slurm" || echo "FSGR needs fsgr_cache"
  echo "COLMAP/VGGT: set SCENE_DIR to a bundle with images symlinked to ${PACK}/images"
else
  echo "Run on Rivanna login node with sbatch."
fi
