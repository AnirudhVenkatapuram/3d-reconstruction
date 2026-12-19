#!/bin/bash
set -euo pipefail
# The CUDA 12.4.1 module was removed; use the corrected compiler setup.
exec bash /home/qzf7nj/nerf/local_artifacts/fsgr_reruns/20261017_corrected_cuda128/submit.sh
