#!/usr/bin/env bash
# Poll Slurm job IDs from a JSON state file until all finish.
#
# State file schema:
#   {
#     "jobs": [{"id": "123", "name": "sfm", "required": true}, ...],
#     "poll_seconds": 120
#   }
#
# Exit codes:
#   0  all required jobs COMPLETED
#   1  a required job FAILED / CANCELLED / TIMEOUT / OUT_OF_MEMORY
#   2  usage / state error
#
#   bash watch_slurm_chain.sh /path/to/COLMAP_OVERNIGHT_STATE.json
#
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=resolve_ns2_python.sh
source "${SCRIPT_DIR}/resolve_ns2_python.sh"
resolve_ns2_python

STATE="${1:-}"
if [[ -z "${STATE}" || ! -f "${STATE}" ]]; then
  echo "Usage: $0 <state.json>" >&2
  exit 2
fi

"${NS2_PYTHON}" - "${STATE}" <<'PY'
import json, subprocess, sys, time
from pathlib import Path

state_path = Path(sys.argv[1])
state = json.loads(state_path.read_text(encoding="utf-8"))
jobs = state.get("jobs") or []
poll = int(state.get("poll_seconds") or 120)
if not jobs:
    print("No jobs in state file", file=sys.stderr)
    sys.exit(2)

terminal_ok = {"COMPLETED"}
terminal_bad = {
    "FAILED", "CANCELLED", "TIMEOUT", "OUT_OF_MEMORY",
    "NODE_FAIL", "PREEMPTED", "BOOT_FAIL", "DEADLINE",
}

def _run_out(cmd):
    # Py3.6-safe: universal_newlines instead of text=
    try:
        out = subprocess.check_output(
            cmd, stderr=subprocess.DEVNULL, universal_newlines=True
        )
        return out
    except (subprocess.CalledProcessError, FileNotFoundError, OSError):
        return None

def sacct_state(job_id: str) -> str:
    out = _run_out(["sacct", "-j", str(job_id), "-n", "-X", "--format=JobID,State", "-P"])
    if out is None or not out.strip():
        out2 = _run_out(["squeue", "-j", str(job_id), "-h", "-o", "%T"])
        if out2 and out2.strip():
            return out2.strip().splitlines()[0]
        return "UNKNOWN"
    lines = [ln.strip() for ln in out.splitlines() if ln.strip()]
    if not lines:
        out2 = _run_out(["squeue", "-j", str(job_id), "-h", "-o", "%T"])
        if out2 and out2.strip():
            return out2.strip().splitlines()[0]
        return "UNKNOWN"
    states = []
    for ln in lines:
        parts = ln.split("|")
        if len(parts) >= 2:
            states.append(parts[1].split()[0])
    if not states:
        return "UNKNOWN"
    for s in states:
        base = s.split("+")[0]
        if base in terminal_bad:
            return base
    if all(s.split("+")[0] in terminal_ok for s in states):
        return "COMPLETED"
    return states[0].split("+")[0]

print(f"Watching {len(jobs)} jobs; poll={poll}s; state={state_path}; python={sys.version.split()[0]}")
while True:
    all_done = True
    for j in jobs:
        jid = str(j["id"])
        name = j.get("name", jid)
        required = bool(j.get("required", True))
        st = sacct_state(jid)
        print(f"  [{name}] {jid} -> {st}", flush=True)
        base = st.split("+")[0] if st else "UNKNOWN"
        if base in terminal_bad:
            if required:
                print(f"FAIL required job {name} ({jid}): {base}", file=sys.stderr)
                state["last_failure"] = {"id": jid, "name": name, "state": base}
                state_path.write_text(json.dumps(state, indent=2) + "\n", encoding="utf-8")
                sys.exit(1)
        elif base not in terminal_ok:
            all_done = False
    if all_done:
        print("All required jobs COMPLETED")
        state["last_failure"] = None
        state_path.write_text(json.dumps(state, indent=2) + "\n", encoding="utf-8")
        sys.exit(0)
    time.sleep(poll)
PY
