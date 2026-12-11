#!/bin/bash
# Submit with explicit resources, account, pose source, and array limit.
set -euo pipefail
cd /home/qzf7nj/nerf/github/jhapl-nerf
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
export OPENBLAS_NUM_THREADS="$OMP_NUM_THREADS"
export MKL_NUM_THREADS="$OMP_NUM_THREADS"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONUNBUFFERED=1
exec /home/qzf7nj/.conda/envs/ns2/bin/python - "$1" <<'PY'
import datetime
import json
import os
from pathlib import Path
import subprocess
import sys
import time

pose_source = sys.argv[1]
index = int(os.environ['SLURM_ARRAY_TASK_ID'])
scene = ['t02', 't04'][index // 3]
budget = [100, 90, 75][index % 3]
root = Path('/scratch/qzf7nj/wriva/paper1_v2')
out = root / 'calibration' / scene / str(budget) / pose_source
status = root / 'logs' / f"calibration_{pose_source}_{os.environ['SLURM_ARRAY_JOB_ID']}_{index}.status.json"
status.parent.mkdir(parents=True, exist_ok=True)
started = time.monotonic()
record = dict(scene=scene, budget=budget, pose_source=pose_source,
              slurm_array_job_id=os.environ['SLURM_ARRAY_JOB_ID'], task=index,
              hostname=os.uname().nodename, started_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
              output=str(out), status='running')
status.write_text(json.dumps(record, indent=2) + '\n')
cmd = [sys.executable, 'wriva_work/scripts/paper1_v2_calibrate.py',
       '--pack', str(root / 'splits' / scene / 'reconstruction' / str(budget)),
       '--heldout-pack', str(root / 'splits' / scene / 'heldout' / str(budget)),
       '--pose-source', pose_source, '--output', str(out), '--threads', os.environ.get('SLURM_CPUS_PER_TASK', '8')]
try:
    result = subprocess.run(cmd)
    record.update(returncode=result.returncode, status='complete' if result.returncode == 0 else 'failed')
except Exception as exc:
    record.update(returncode=1, status='failed', error=repr(exc))
record.update(elapsed_seconds=time.monotonic() - started,
              ended_utc=datetime.datetime.now(datetime.timezone.utc).isoformat())
temporary = status.with_suffix('.tmp')
temporary.write_text(json.dumps(record, indent=2) + '\n')
temporary.replace(status)
raise SystemExit(record['returncode'])
PY
