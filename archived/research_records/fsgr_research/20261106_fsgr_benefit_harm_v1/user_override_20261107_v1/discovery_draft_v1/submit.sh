#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
echo 'DRAFT ONLY: no submission. Verify real-trainer correctness, map-on integration, input locks and scientific release first.' >&2
exit 1
# Future submission only after a separate, fully reviewed release:
# sbatch --output=slurm_%A_%a.out draft_array.slurm
