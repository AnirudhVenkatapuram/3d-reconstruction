#!/bin/bash
set -euo pipefail
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
/home/qzf7nj/.conda/envs/ns2/bin/python /sfs/gpfs/tardis/home/qzf7nj/nerf/local_artifacts/fsgr_research/20261101_component_attribution_v1/collect_new_attribution.py --schedule
