#!/usr/bin/env bash
# Submit Slurm array using manifest.tsv (tab-separated; last column = pack path).
set -euo pipefail
: "${MANIFEST:?export MANIFEST=/path/to/manifest.tsv}"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
N="${N_TASKS:-$(($(wc -l < "$MANIFEST") - 1))}"
export MANIFEST
sbatch --array="1-$N" "$HERE/rivanna_train_array.slurm"
