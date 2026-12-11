#!/usr/bin/env python3
"""Draft fixed B4 scene-level contrast computation, no execution authority.

Input is one numeric DreamSim mean per scene, seed, context, and arm. This
strict complete-case draft aborts on missing or duplicate rows rather than
silently dropping scientific failures. It never reads images or fits models.
"""
import csv
import json
import math
import sys
from pathlib import Path
from scipy.stats import t

SCENES = ('bicycle', 'garden', 'room', 'train', 'truck', 'playroom')
SEEDS = ('42', '43')
CONTEXTS = ('off', 'aligned')
ARMS = ('C00', 'C10', 'C01', 'C11', 'CS')
FAMILY = ('D', 'E_off', 'E_aligned', 'R_aligned', 'K_aligned')


def analyze(rows):
    expected = {(s, z, m, a) for s in SCENES for z in SEEDS for m in CONTEXTS for a in ARMS}
    data = {}
    for row in rows:
        key = tuple(row[k] for k in ('scene', 'seed', 'context', 'arm'))
        if key not in expected:
            raise ValueError(f'unexpected contrast input: {key}')
        if key in data:
            raise ValueError(f'duplicate contrast input: {key}')
        value = float(row['dreamsim_mean'])
        if not math.isfinite(value):
            raise ValueError(f'nonfinite contrast input: {key}')
        data[key] = value
    missing = expected - data.keys()
    if missing:
        raise ValueError(f'missing {len(missing)} planned rows; failures require explicit audit')

    def y(scene, context, arm):
        return sum(data[(scene, seed, context, arm)] for seed in SEEDS) / len(SEEDS)

    per_scene = {}
    for scene in SCENES:
        e0 = y(scene, 'off', 'C11') - y(scene, 'off', 'C00')
        e1 = y(scene, 'aligned', 'C11') - y(scene, 'aligned', 'C00')
        per_scene[scene] = {'D': e1-e0, 'E_off': e0, 'E_aligned': e1,
                            'R_aligned': y(scene, 'aligned', 'C11')-y(scene, 'aligned', 'C10'),
                            'K_aligned': y(scene, 'aligned', 'C11')-y(scene, 'aligned', 'CS')}
    critical = float(t.ppf(0.995, len(SCENES)-1))
    summary = {}
    for contrast in FAMILY:
        vals = [per_scene[s][contrast] for s in SCENES]
        mean = sum(vals) / len(vals)
        se = math.sqrt(sum((v-mean)**2 for v in vals)/(len(vals)-1)/len(vals))
        summary[contrast] = {'mean': mean, 'standard_error': se,
                             'interval_99_percent': [mean-critical*se, mean+critical*se],
                             'n_scenes': len(vals)}
    return {'status': 'DRAFT_ANALYSIS_NOT_A_RELEASE', 'units': 'DreamSim lower is better',
            'interval': 'five Bonferroni-adjusted 99% two-sided paired scene-level t intervals, df=5',
            'critical_value': critical, 'per_scene': per_scene, 'summary': summary,
            'limitations': 'Fixed six scenes and two seeds; no claim decision, tails, other metrics, failures, or exposure audit included.'}


def main():
    if len(sys.argv) != 3:
        raise SystemExit('usage: confirmation_contrasts.py input.csv output.json')
    with Path(sys.argv[1]).open(newline='') as f:
        result = analyze(csv.DictReader(f))
    with Path(sys.argv[2]).open('x') as f:
        json.dump(result, f, indent=2, allow_nan=False)
        f.write('\n')


if __name__ == '__main__':
    main()
