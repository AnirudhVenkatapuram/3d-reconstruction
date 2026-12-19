#!/bin/bash
set -euo pipefail
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
cd /sfs/gpfs/tardis/home/qzf7nj/nerf/github/jhapl-nerf
export PYTHONPATH=fsgr
/home/qzf7nj/.conda/envs/ns2/bin/python fsgr/scripts/dropout_transport_study.py --prepare
