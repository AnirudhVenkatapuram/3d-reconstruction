#!/bin/bash
#SBATCH --job-name=wriva_ns
#SBATCH --array=1-4
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=12:00:00
#SBATCH -p gpu
#SBATCH --gres=gpu:1
#SBATCH -o slurm_logs/%x_%A_%a.out
#SBATCH -e slurm_logs/%x_%A_%a.err
#
# Train one Nerfstudio pack per array task using manifest.tsv (path column).
# Prepare manifest with prep_variants.py or hand-edit path list.
#
# Usage (from nerf repo root so logs land in ./slurm_logs/):
#   export MANIFEST=/path/to/manifest.tsv
#   sbatch wriva_work/scripts/stress_pipeline/rivanna_train_array.slurm
set -euo pipefail
TASK_ID="${SLURM_ARRAY_TASK_ID:-1}"
LINE="$(sed -n "$((TASK_ID + 1))p" "${MANIFEST:?set MANIFEST to manifest.tsv}")"
PACK="$(echo "$LINE" | awk -F'\t' '{print $NF}')"
export NERF_PACK="$PACK"
export MAX_ITER="${MAX_ITER:-20000}"
module purge || true
source ~/.bashrc || true
conda activate nerfstudio
bash "$(dirname "$0")/../train_nerfacto_wriva.sh"
