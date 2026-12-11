#!/bin/bash
set -euo pipefail
# Preserve completed models and retry only the failed work.
exec bash /home/qzf7nj/nerf/local_artifacts/fsgr_reruns/20261018_recovery_a100/submit.sh
