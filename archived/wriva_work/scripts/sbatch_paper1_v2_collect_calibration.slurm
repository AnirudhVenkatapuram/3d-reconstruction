#!/bin/bash
set -euo pipefail
cd /home/qzf7nj/nerf/github/jhapl-nerf
exec /home/qzf7nj/.conda/envs/ns2/bin/python wriva_work/scripts/paper1_v2_collect_calibration.py \
  --output-dir papers/paper1/results_v2 \
  --receipt papers/paper1/calibration_submissions_v2.json
