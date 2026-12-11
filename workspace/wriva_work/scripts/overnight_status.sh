#!/usr/bin/env bash
# Overnight status snapshot for the monitor agent.
# Prints a compact report to stdout; exit 0 always unless usage error.
set -euo pipefail
: "${USER:=$(whoami)}"
REPO="${REPO:-/home/qzf7nj/nerf}"
cd "${REPO}"

echo "=== overnight_status $(date -Is) ==="
echo "-- controller --"
pgrep -af 'colmap_overnight_(recover|controller)' || echo "(none running)"
echo "-- squeue --"
squeue -u "${USER}" -o '%.18i %.10P %.28j %.8T %.10M %.6D %R' 2>/dev/null || echo "(squeue failed)"
echo "-- recent sacct (6h) failed/timeout --"
sacct -u "${USER}" --starttime="$(date -d '6 hours ago' -Is 2>/dev/null || date -Is)" \
  -X -n --format=JobID,JobName%24,State,ExitCode,Elapsed 2>/dev/null \
  | awk '$3 ~ /FAILED|TIMEOUT|CANCELLED|OUT_OF_MEMORY/' | tail -20 || true
echo "-- jobs md (tail) --"
tail -n 25 wriva_work/COLMAP_OVERNIGHT_JOBS.md 2>/dev/null || true
echo "-- controller log (tail) --"
tail -n 25 wriva_work/COLMAP_OVERNIGHT_CONTROLLER.log 2>/dev/null || true
echo "-- qc --"
QC="/scratch/${USER}/wriva/wriva_work_exports/t02_v01_s00_input_locked_v2_100/pose_exports/colmap_100pct/colmap_pose_qc.json"
if [[ -f "${QC}" ]]; then
  /home/qzf7nj/.conda/envs/ns2/bin/python - "${QC}" <<'PY'
import json,sys
q=json.load(open(sys.argv[1]))
print({k:q.get(k) for k in ("pass","train_registered","test_registered","median_trans_err_m") if k in q or True})
print("pass=", q.get("pass"), "keys=", sorted(q.keys())[:20])
PY
else
  echo "QC missing: ${QC}"
fi
echo "=== end ==="
