#!/usr/bin/env python3
"""Draft LPIPS coefficient calculation; actual gradients must be measured separately.

This program does not load images or models and does not authorize training.
The input must come from the fixed, validated eight training views per capture.
"""
import json
import math
import statistics
import sys
from pathlib import Path


def calibrate(view_draft, rows):
    expected = {(cap, view['path']) for cap, entry in view_draft['captures'].items()
                for view in entry['views']}
    if (set(view_draft['captures']) != {'t02', 't04'} or len(expected) != 16 or
            any(len(entry['views']) != 8 for entry in view_draft['captures'].values())):
        raise ValueError('need eight distinct selected training views per capture')
    observed = {}
    for row in rows:
        key = (row['capture'], row['path'])
        if key not in expected or key in observed:
            raise ValueError('unexpected or duplicated calibration view')
        if row['seed'] != 42 or row['checkpoint_step'] != 1000:
            raise ValueError('calibration requires the seed-42 step-1000 prefix')
        feature, lpips = float(row['beta_vggt_rgb_grad_norm']), float(row['lpips_rgb_grad_norm'])
        if not all(math.isfinite(v) and v > 0 for v in (feature, lpips)):
            raise ValueError('zero or nonfinite gradient norm is a calibration failure')
        observed[key] = (feature, lpips)
    if set(observed) != expected:
        raise ValueError('missing predetermined calibration view')
    feature_median = statistics.median(value[0] for value in observed.values())
    lpips_median = statistics.median(value[1] for value in observed.values())
    coefficient = feature_median / lpips_median
    if not math.isfinite(coefficient) or coefficient <= 0:
        raise ValueError('calibration coefficient must be finite and positive')
    return {'status': 'DRAFT_CALCULATION_NOT_A_RELEASE', 'views': len(observed),
            'feature_median': feature_median, 'unweighted_lpips_median': lpips_median,
            'coefficient': coefficient,
            'rule': 'ratio of medians across the 16 predetermined training views; no quality selection'}


def main():
    if len(sys.argv) != 4:
        raise SystemExit('usage: lpips_calibration.py views.json gradient_rows.json output.json')
    result = calibrate(json.loads(Path(sys.argv[1]).read_text()), json.loads(Path(sys.argv[2]).read_text()))
    with Path(sys.argv[3]).open('x') as f:
        json.dump(result, f, indent=2, allow_nan=False)
        f.write('\n')


if __name__ == '__main__':
    main()
