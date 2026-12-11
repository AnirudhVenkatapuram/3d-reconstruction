#!/usr/bin/env python3
"""Collect versioned recovery attempts alongside preserved original successes.

The original production manifest and failed outputs stay unchanged. Recovery
may change launch plumbing, or explicitly documented empty-validation support,
but must preserve scientific axes, scoring identities and iteration budgets.
"""
import argparse
import copy
import hashlib
import json
from pathlib import Path
import subprocess
import sys

AXES = ('scene', 'budget', 'track', 'pose_source', 'renderer', 'seed', 'iterations')


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def merge(base, recoveries):
    effective = copy.deepcopy(base)
    index = {c['cell_id']: c for c in effective['cells']}
    if len(index) != len(effective['cells']):
        raise ValueError('Duplicate original cell identities')
    replaced = set()
    for recovery in recoveries:
        for cell in recovery['cells']:
            ident = cell['cell_id']
            if ident not in index or ident in replaced:
                raise ValueError(f'Unknown or overlapping recovery cell {ident}')
            old = index[ident]
            if any(cell[k] != old[k] for k in AXES) or cell['scoring_filenames'] != old['scoring_filenames']:
                raise ValueError(f'Recovery changes scientific condition: {ident}')
            if Path(cell['output']) == Path(old['output']):
                raise ValueError('Recovery must use a new output directory')
            if (Path(old['output'])/'evaluation/metrics_dreamsim.json').exists():
                raise ValueError(f'Recovery would replace a completed scientific result: {ident}')
            updated = copy.deepcopy(cell)
            updated['prior_attempt_output'] = old['output']
            updated.setdefault('expected_runner_sha256', recovery.get('source_snapshot', {}).get('sha256', {}).get('paper1_v2_run.py'))
            index[ident].clear()
            index[ident].update(updated)
            replaced.add(ident)
    effective['recovery_overlay'] = dict(replaced_cells=sorted(replaced), count=len(replaced),
        policy='Original successes preserved; failed/guard-skipped attempts retained at prior_attempt_output')
    return effective


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base', type=Path, required=True)
    parser.add_argument('--recovery', type=Path, action='append', required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--results-dir', type=Path, required=True)
    args = parser.parse_args()
    if args.output.resolve() == args.base.resolve():
        raise ValueError('The immutable base manifest cannot be overwritten')
    base = json.loads(args.base.read_text())
    recoveries = [json.loads(path.read_text()) for path in args.recovery]
    result = merge(base, recoveries)
    result['recovery_overlay']['base_manifest'] = dict(path=str(args.base.resolve()), sha256=sha(args.base))
    result['recovery_overlay']['recovery_manifests'] = [dict(path=str(p.resolve()), sha256=sha(p)) for p in args.recovery]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2)+'\n')
    subprocess.run([sys.executable, str(Path(__file__).with_name('paper1_v2_collect.py')),
        '--manifest', str(args.output), '--output', str(args.results_dir), '--validate-controls'], check=True)


if __name__ == '__main__':
    main()
