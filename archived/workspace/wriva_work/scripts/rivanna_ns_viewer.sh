#!/usr/bin/env bash
# Start Nerfstudio ns-viewer on a GPU node and print SSH port-forward recipes for Rivanna/UVA.
#
# Usage (inside an interactive GPU session on a compute node):
#   conda activate ns2
#   module load gcc/11.4.0 cuda/12.4.1   # if needed for gsplat
#   CONFIG=/path/to/config.yml ./rivanna_ns_viewer.sh
#
# Default CONFIG (override with env): latest splatfacto COLMAP v2 on 100% VGGT bundle.

set -euo pipefail

: "${USER:=$(whoami)}"
PORT="${PORT:-7007}"
# Latest by path sort — override if you want a specific run.
DEFAULT_CONFIG="${DEFAULT_CONFIG:-$(find "/scratch/${USER}/wriva/vggt_bundles/100pct/gs_outputs_colmap_v2" -name config.yml 2>/dev/null | sort | tail -1)}"
CONFIG="${CONFIG:-$DEFAULT_CONFIG}"

if [[ -z "${CONFIG}" || ! -f "${CONFIG}" ]]; then
  echo "Set CONFIG=.../config.yml (file not found: ${CONFIG:-empty})" >&2
  exit 1
fi

echo "Using config: ${CONFIG}"
echo "Binding viewer to 0.0.0.0:${PORT} (all interfaces on this compute node)."
echo ""

LOGIN_HOST="${LOGIN_HOST:-login.hpc.virginia.edu}"
HN="$(hostname -s)"
echo "=== On your laptop (new terminal), after this viewer is running ==="
echo ""
echo "Option A — two SSH hops (works when you can SSH from login → this node):"
echo "  ssh -J ${USER}@${LOGIN_HOST} -L ${PORT}:127.0.0.1:${PORT} ${USER}@${HN}.hpc.virginia.edu"
echo "  # If .hpc.virginia.edu does not resolve, use the short hostname from: hostname"
echo "  ssh -J ${USER}@${LOGIN_HOST} -L ${PORT}:127.0.0.1:${PORT} ${USER}@${HN}"
echo ""
echo "Then open: http://127.0.0.1:${PORT}"
echo ""
echo "Option B — reverse tunnel from this node to login (often most reliable):"
echo "  # Terminal 2 on THIS compute node:"
echo "  ssh -N -R ${PORT}:127.0.0.1:${PORT} ${USER}@${LOGIN_HOST}"
echo "  # On laptop:"
echo "  ssh -N -L ${PORT}:127.0.0.1:${PORT} ${USER}@${LOGIN_HOST}"
echo "  # Browser: http://127.0.0.1:${PORT}"
echo ""
echo "Option C — UVA Open OnDemand Desktop / FastX (browser on cluster VM):"
echo "  https://www.rc.virginia.edu/userinfo/hpc/ood/"
echo "  Run the same ns-viewer command inside the desktop; use its browser to localhost:${PORT}."
echo ""

exec ns-viewer \
  --load-config "${CONFIG}" \
  --viewer.websocket-host 0.0.0.0 \
  --viewer.websocket-port "${PORT}"
