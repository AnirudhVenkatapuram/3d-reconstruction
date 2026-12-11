#!/usr/bin/env python3
"""Snapshot observed FSGR source and Python package metadata; not a release lock."""
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import subprocess
import sys
import datetime

repo = Path('/sfs/gpfs/tardis/home/qzf7nj/nerf/github/jhapl-nerf')
out = Path(sys.argv[1])
result = {'job_id': os.environ.get('SLURM_JOB_ID'), 'scope': 'observed FSGR Git-tracked and nonignored untracked files; not dependency or release lock', 'files': [], 'issues': []}
try:
    paths = subprocess.check_output(['git', '-C', str(repo), 'ls-files', '-z', '--cached', '--others', '--exclude-standard', '--', 'fsgr'])
    for name in sorted(set(os.fsdecode(p) for p in paths.split(b'\0') if p)):
        p = repo / name
        if not p.is_file():
            result['issues'].append({'path': name, 'error': 'not a regular file or missing'})
            continue
        h = hashlib.sha256()
        with p.open('rb') as f:
            for chunk in iter(lambda: f.read(1024 * 1024), b''):
                h.update(chunk)
        result['files'].append({'path': name, 'bytes': p.stat().st_size, 'sha256': h.hexdigest()})
    result['head'] = subprocess.check_output(['git', '-C', str(repo), 'rev-parse', 'HEAD'], text=True).strip()
    result['git_status'] = subprocess.check_output(['git', '-C', str(repo), 'status', '--porcelain', '--', 'fsgr'], text=True).splitlines()
    result['python'] = {'executable': sys.executable, 'version': sys.version}
    result['packages'] = sorted([{'name': d.metadata.get('Name', ''), 'version': d.version} for d in importlib.metadata.distributions()], key=lambda x: (x['name'].lower(), x['version']))
    result['status'] = 'PASS_INVENTORY_ONLY' if not result['issues'] else 'INCOMPLETE'
except Exception as exc:
    result['status'] = 'ERROR'
    result['error'] = f'{type(exc).__name__}: {exc}'
result['completed_utc'] = datetime.datetime.now(datetime.timezone.utc).isoformat()
with out.open('x') as f:
    json.dump(result, f, indent=2)
    f.write('\n')
if result['status'] != 'PASS_INVENTORY_ONLY':
    raise SystemExit(1)
