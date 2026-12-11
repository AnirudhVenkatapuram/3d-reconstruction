#!/usr/bin/env python3
"""Run exact previously interrupted CPU suites; never issue release."""
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parent
BASE = ROOT.parent
CASES = (
    ('setup_identity', BASE / 'b2_v7_pure_setup_identity_repair_20261107_v1',
     ('test_setup_hook', 'test_reconciled', 'test_contracts', 'test_wiring')),
    ('calibration_provider', BASE / 'b1_lpips_two_capture_provider_20261107_v2',
     ('test_pure_integration', 'test_two_capture', 'test_calibration')),
)


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda: f.read(1024 * 1024), b''):
            h.update(b)
    return h.hexdigest()


def write_once(path, obj):
    with path.open('x') as f:
        json.dump(obj, f, indent=2, allow_nan=False)
        f.write('\n'); f.flush(); os.fsync(f.fileno())


def verify_inputs():
    manifest = json.loads((ROOT / 'SOURCE_MANIFEST.json').read_text())
    issues = []
    for item in manifest['files']:
        path = Path(item['path'])
        if sha(path) != item['sha256']:
            issues.append(str(path))
    if issues:
        raise RuntimeError('pinned input changed: ' + ', '.join(issues))


def main():
    job = os.environ.get('SLURM_JOB_ID', '')
    if not re.fullmatch(r'\d+', job) or os.environ.get('CUDA_VISIBLE_DEVICES') != '':
        raise RuntimeError('CPU Slurm and explicitly hidden CUDA are required')
    line = subprocess.check_output(['scontrol', 'show', 'job', '-o', job], text=True)
    fields = dict(x.split('=', 1) for x in line.split() if '=' in x)
    if fields.get('JobId') != job or fields.get('JobState') != 'RUNNING':
        raise RuntimeError('unexpected job identity/state')
    if fields.get('Account') != 'ml_at_uva' or fields.get('Partition') not in ('standard', 'standard-rivanna'):
        raise RuntimeError('wrong account/partition')
    tres = fields.get('AllocTRES', '')
    if not tres or re.search(r'(?:^|,)gres/gpu(?::[^=,]+)?=', tres):
        raise RuntimeError('CPU allocation required; GPU allocations are forbidden')
    out = ROOT / ('AUDIT_' + job)
    out.mkdir(mode=0o700, exist_ok=False)
    write_once(out / 'STARTED.json', {'job_id': job, 'phase': 'B1', 'gpu': False})
    results = []
    env = dict(os.environ, CUDA_VISIBLE_DEVICES='', PYTHONDONTWRITEBYTECODE='1')
    try:
        verify_inputs()
        for name, cwd, tests in CASES:
            start = time.monotonic()
            row = {'suite': name, 'cwd': str(cwd), 'tests': tests, 'status': 'ERROR'}
            try:
                with (out / (name + '.stdout')).open('x') as stdout, (out / (name + '.stderr')).open('x') as stderr:
                    cmd = [sys.executable, '-m', 'unittest', '-v', *tests]
                    try:
                        p = subprocess.run(cmd, cwd=cwd, env=env, stdout=stdout, stderr=stderr,
                                           timeout=240, check=False)
                        row['exit_code'] = p.returncode
                        row['status'] = 'PASS_SYNTHETIC_CPU' if p.returncode == 0 else 'FAIL'
                    except subprocess.TimeoutExpired:
                        row['status'] = 'TIMEOUT'; row['timeout_seconds'] = 240
                    finally:
                        stdout.flush(); os.fsync(stdout.fileno()); stderr.flush(); os.fsync(stderr.fileno())
                verify_inputs()
            except Exception as exc:
                row.update(status='ERROR', error=f'{type(exc).__name__}: {exc}')
            row['elapsed_seconds'] = time.monotonic() - start
            results.append(row)
            write_once(out / (name + '.json'), row)
        status = 'PASS_SYNTHETIC_CPU_ONLY' if all(r['status'] == 'PASS_SYNTHETIC_CPU' for r in results) else 'FAIL_OR_GAP'
    except Exception as exc:
        status = 'ERROR'; results.append({'status': 'ERROR', 'error': f'{type(exc).__name__}: {exc}'})
    final = {'job_id': job, 'status': status, 'gpu': False, 'results': results,
             'scope': 'Synthetic CPU fixtures only; fake Trainer.setup method invocation in setup suite, no actual research model/dataset, GPU, scientific fit or release.'}
    write_once(out / 'RESULT.json', final)
    if status != 'PASS_SYNTHETIC_CPU_ONLY': raise SystemExit(1)


if __name__ == '__main__': main()
