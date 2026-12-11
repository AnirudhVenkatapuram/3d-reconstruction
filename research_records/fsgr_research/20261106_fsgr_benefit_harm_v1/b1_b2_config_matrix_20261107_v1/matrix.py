"""CPU Slurm-only 24-row read-only constructor audit; no job submission."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

if len(sys.argv) != 3:
    raise SystemExit('usage: matrix.py SPEC_JSON NEW_OUTPUT_JSON')
if os.environ.get('CUDA_VISIBLE_DEVICES') != '' or not os.environ.get('SLURM_JOB_ID'):
    raise SystemExit('CPU Slurm allocation with CUDA explicitly hidden required')
spec_path, output = map(Path, sys.argv[1:])
spec = json.loads(spec_path.read_text())
env = dict(os.environ, CUDA_VISIBLE_DEVICES='')
rows = []
script = Path(__file__).resolve().parent / 'row.py'
for capture in ('t02', 't04'):
    for seed in (42, 43):
        for arm in ('N', 'Z', 'C00', 'C10', 'C01', 'C11'):
            cmd = [sys.executable, str(script), '--spec', str(spec_path), '--capture', capture,
                   '--seed', str(seed), '--arm', arm]
            record = {'capture': capture, 'seed': seed, 'arm': arm}
            try:
                p = subprocess.run(cmd, env=env, text=True, capture_output=True, timeout=300)
                record.update(returncode=p.returncode, stdout=p.stdout, stderr=p.stderr)
                payloads = [x[len('B2_CONFIG_AUDIT_JSON='):] for x in p.stdout.splitlines()
                            if x.startswith('B2_CONFIG_AUDIT_JSON=')]
                if len(payloads) == 1:
                    record['result'] = json.loads(payloads[0])
            except Exception as exc:
                record['exception'] = repr(exc)
            rows.append(record)
result = {'job_id': os.environ['SLURM_JOB_ID'],
          'spec_sha256': hashlib.sha256(spec_path.read_bytes()).hexdigest(), 'rows': rows,
          'status': 'PASS' if len(rows) == 24 and all(r.get('returncode') == 0 and
              r.get('result', {}).get('status') == 'PASS' for r in rows) else 'FAIL',
          'scope': 'configuration only; CUDA hidden; no trainer setup, restore or training'}
with output.open('x') as stream:
    json.dump(result, stream, indent=2); stream.write('\n')
print(json.dumps({'status': result['status'], 'rows': len(rows), 'output': str(output)}))
if result['status'] != 'PASS': raise SystemExit(1)
