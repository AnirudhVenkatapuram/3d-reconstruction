#!/bin/bash
#SBATCH -A spinquest_standard
#SBATCH -p gpu
#SBATCH --gres=gpu:1
#SBATCH -c 4
#SBATCH -t 8:00:00
#SBATCH -J ssas_train
#SBATCH -o slurm_logs/%x_%j.out
#SBATCH -e slurm_logs/%x_%j.err
#SBATCH --mem=128G
set -euo pipefail
PACK="${NERF_PACK:-${PACK:?}}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
# shellcheck source=../env/scratch_paths.sh
source "${SCRIPT_DIR}/env/scratch_paths.sh"
MAX_ITER="${MAX_ITER:-30000}"
DOWNSCALE="${DOWNSCALE:-4}"
OUTPUT_TAG="${OUTPUT_TAG:-outputs_ssas_crossalt_i30k}"
CONDA_ENV="${CONDA_ENV:-ssas}"
source "$(conda info --base)/etc/profile.d/conda.sh"
if [[ -d "${CONDA_ENVS_PATH}/${CONDA_ENV}" ]]; then
  conda activate "${CONDA_ENVS_PATH}/${CONDA_ENV}"
else
  conda activate "${CONDA_ENV}"
fi
export PYTHONNOUSERSITE=1
module load gcc/11.4.0 2>/dev/null || true
module load cuda/12.4.1 2>/dev/null || true
cd "${PACK}"
DS_DIR="${PACK}/images_${DOWNSCALE}"
if [[ ! -d "${DS_DIR}" ]]; then
  mkdir -p "${DS_DIR}"
  python3 -c "
from pathlib import Path
from PIL import Image
src, dst, f = Path('images'), Path('images_${DOWNSCALE}'), ${DOWNSCALE}
for p in sorted(src.iterdir()):
    if p.suffix.lower() not in ('.jpg','.jpeg','.png'): continue
    im = Image.open(p)
    im.resize((im.width//f, im.height//f), Image.LANCZOS).save(dst/p.name, quality=95)
"
fi
echo y | ns-train ssas \
  --max-num-iterations "${MAX_ITER}" \
  --viewer.quit-on-train-completion True \
  --output-dir "${PACK}/${OUTPUT_TAG}" \
  --vis tensorboard \
  --pipeline.model.feature-cache-dir "${PACK}/ssas_cache" \
  --pipeline.model.cull-scale-thresh 0.5 \
  --pipeline.model.cull-alpha-thresh 0.005 \
  --pipeline.model.densify-grad-thresh 0.0004 \
  nerfstudio-data --data . --downscale-factor "${DOWNSCALE}"
