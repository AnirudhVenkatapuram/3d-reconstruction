#!/bin/bash
#SBATCH --account=ml_at_uva
#SBATCH --partition=standard
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G
#SBATCH --time=00:15:00
#SBATCH --job-name=core44_teacher_hash
set -euo pipefail
TARGET=/home/qzf7nj/.cache/huggingface/hub/models--facebook--VGGT-1B/snapshots/860abec7937da0a4c03c41d3c269c366e82abdf9/model.safetensors
EXPECTED=f164acf60724910d8fe1578bb499d800850c7bb0948db7555c413f9fbe60467e
printf '%s  %s\n' "$EXPECTED" "$TARGET" | sha256sum -c -
