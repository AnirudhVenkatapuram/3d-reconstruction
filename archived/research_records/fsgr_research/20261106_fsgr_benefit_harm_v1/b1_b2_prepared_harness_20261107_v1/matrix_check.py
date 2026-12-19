"""Read-only 16-row constructor audit; run in a standard CPU Slurm allocation.

All row subprocess outputs, exceptions and return codes are preserved. It does
not submit jobs. One process per row prevents FSGR source snapshot contamination
between t02 and t04. The supplied output must be a fresh path.
"""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

parser = argparse.ArgumentParser()
parser.add_argument('--output', type=Path, required=True)
args = parser.parse_args()
if os.environ.get('CUDA_VISIBLE_DEVICES') != '':
    raise RuntimeError('explicit CUDA_VISIBLE_DEVICES="" required')
if not os.environ.get('SLURM_JOB_ID'):
    raise RuntimeError('standard CPU Slurm allocation required for matrix audit')
if args.output.exists():
    raise RuntimeError('refusing to overwrite audit output')
env = dict(os.environ)
env['CUDA_VISIBLE_DEVICES'] = ''
script = Path(__file__).resolve().parent / 'prepare_b2.py'
rows = []
for capture in ('t02', 't04'):
    for seed in (42, 43):
        for arm in ('C00', 'C10', 'C01', 'C11'):
            command = [sys.executable, str(script), '--capture', capture, '--seed', str(seed), '--arm', arm]
            try:
                process = subprocess.run(command, env=env, text=True, capture_output=True, check=False, timeout=300)
                row = {'capture': capture, 'seed': seed, 'arm': arm, 'returncode': process.returncode,
                       'stdout': process.stdout, 'stderr': process.stderr}
            except Exception as exc:
                row = {'capture': capture, 'seed': seed, 'arm': arm, 'exception': repr(exc)}
            rows.append(row)
result = {'slurm_job_id': os.environ['SLURM_JOB_ID'], 'rows': rows,
          'status': 'PASS' if len(rows) == 16 and all(r.get('returncode') == 0 for r in rows) else 'FAIL',
          'scope': 'CPU constructor/hard blocks only, no setup/restore/GPU/scientific outcome'}
with args.output.open('x') as f:
    json.dump(result, f, indent=2, sort_keys=True)
    f.write('\n')
print(json.dumps({'status': result['status'], 'rows': len(rows), 'output': str(args.output)}))
if result['status'] != 'PASS':
    sys.exit(1)
