#!/bin/bash
#SBATCH --job-name=u1_data_acquisition
#SBATCH --account=ml_at_uva
#SBATCH --partition=standard
#SBATCH --time=03:00:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --output=/sfs/gpfs/tardis/home/qzf7nj/nerf/local_artifacts/fsgr_research/20261106_understanding_allocation_v1/u1/data_worker/acquisition_v1/slurm-%j.out
#SBATCH --error=/sfs/gpfs/tardis/home/qzf7nj/nerf/local_artifacts/fsgr_research/20261106_understanding_allocation_v1/u1/data_worker/acquisition_v1/slurm-%j.err
set -euo pipefail
export DATA_DIR=/scratch/qzf7nj/wriva/fsgr_research/20261106_understanding_allocation_data_v1
mkdir -p "$DATA_DIR/archives" "$DATA_DIR/extracted"
printf 'job=%s host=%s start=%s\n' "$SLURM_JOB_ID" "$(hostname)" "$(date -u -Is)"
trap 'rc=$?; printf "exit=%s end=%s\n" "$rc" "$(date -u -Is)"; exit "$rc"' EXIT
curl -fL --retry 2 --connect-timeout 30 --max-time 8000 -o "$DATA_DIR/archives/360_v2.zip.part" https://storage.googleapis.com/gresearch/refraw360/360_v2.zip
mv "$DATA_DIR/archives/360_v2.zip.part" "$DATA_DIR/archives/360_v2.zip"
curl -fL --retry 2 --connect-timeout 30 --max-time 1800 -o "$DATA_DIR/archives/tandt_db.zip.part" https://repo-sam.inria.fr/fungraph/3d-gaussian-splatting/datasets/input/tandt_db.zip
mv "$DATA_DIR/archives/tandt_db.zip.part" "$DATA_DIR/archives/tandt_db.zip"
sha256sum "$DATA_DIR/archives/360_v2.zip" "$DATA_DIR/archives/tandt_db.zip" > "$DATA_DIR/archives/SHA256SUMS"
unzip -Z -1 "$DATA_DIR/archives/360_v2.zip" > "$DATA_DIR/archives/360_v2.contents.txt"
unzip -Z -1 "$DATA_DIR/archives/tandt_db.zip" > "$DATA_DIR/archives/tandt_db.contents.txt"
unzip -q "$DATA_DIR/archives/360_v2.zip" 'bicycle/*' 'garden/*' 'room/*' -d "$DATA_DIR/extracted/mip360"
unzip -q "$DATA_DIR/archives/tandt_db.zip" 'tandt/train/*' 'tandt/truck/*' 'db/playroom/*' -d "$DATA_DIR/extracted/3dgs"
printf 'acquisition_extract_complete\n'
