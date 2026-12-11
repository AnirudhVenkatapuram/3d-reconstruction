#!/usr/bin/env python3
"""CPU batch audit of historically recorded derived guides; not a release lock."""
import hashlib
import json
import os
from pathlib import Path
import sys

ROOT = Path('/scratch/qzf7nj/wriva/fsgr_research')
EXPECTED_COUNTS = {'t02': 85, 't04': 255}


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def audit(cap):
    derived = ROOT / f'20261101_{cap}_paired_growth_attribution_v1'
    guide_dir = (derived / 'guides').resolve(strict=True)
    plan_path = derived / 'PLAN.json'
    provenance_path = ROOT / f'20261028_{cap}_heldout_attention_cache_v1/attention/provenance.json'
    plan = json.loads(plan_path.read_text())
    provenance = json.loads(provenance_path.read_text())
    entries = {}
    for raw, expected in plan['input_sha256'].items():
        candidate = Path(raw)
        if candidate.parent.resolve() != guide_dir:
            continue
        if candidate.name in entries:
            raise ValueError(f'duplicate guide: {candidate.name}')
        entries[candidate.name] = {'raw': raw, 'resolved': str(candidate.resolve(strict=True)),
                                   'expected': expected, 'actual': digest(candidate)}
    expected_names = {Path(name).stem + '.npz' for name in provenance['input_sha256']}
    issues = []
    if len(entries) != EXPECTED_COUNTS[cap]:
        issues.append(f'expected {EXPECTED_COUNTS[cap]} guides, got {len(entries)}')
    if set(entries) != expected_names:
        issues.append(f'guide/training ID mismatch: missing={sorted(expected_names-set(entries))}, extra={sorted(set(entries)-expected_names)}')
    if not provenance.get('train_only'):
        issues.append('attention provenance does not assert train-only')
    bad = [name for name, item in entries.items() if item['expected'] != item['actual']]
    if bad:
        issues.append(f'hash mismatch: {bad}')
    return {'capture': cap, 'plan_sha256': digest(plan_path),
            'attention_provenance_sha256': digest(provenance_path),
            'expected_count': EXPECTED_COUNTS[cap], 'actual_count': len(entries),
            'training_id_count': len(expected_names), 'issues': issues, 'entries': entries}


def main():
    if len(sys.argv) != 2:
        raise SystemExit('usage: audit.py OUTPUT_JSON (must not exist)')
    out = Path(sys.argv[1])
    result = {'job_id': os.environ.get('SLURM_JOB_ID'), 'captures': {}}
    try:
        for cap in EXPECTED_COUNTS:
            result['captures'][cap] = audit(cap)
        result['status'] = 'PASS' if all(not v['issues'] for v in result['captures'].values()) else 'FAIL'
    except Exception as exc:
        result['status'] = 'ERROR'
        result['error'] = f'{type(exc).__name__}: {exc}'
    with out.open('x') as f:
        json.dump(result, f, indent=2)
        f.write('\n')
    if result['status'] != 'PASS':
        raise SystemExit(1)


if __name__ == '__main__':
    main()
