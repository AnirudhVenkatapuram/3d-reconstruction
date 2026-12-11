#!/usr/bin/env python3
"""Collect only completed canonical v2 experiments, preserving failures/coverage.

Never imputes an image-quality value for an unregistered or failed target.
Native-support and common-support tables are separate. Contrasts pair exact
target identities within a capture/seed; no independent-scene p-values.
"""
from __future__ import annotations
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import statistics
import subprocess
import sys

METRICS = ('dreamsim', 'psnr', 'ssim', 'lpips')
AXES = ('scene', 'budget', 'track', 'pose_source', 'renderer', 'seed')


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def csv_write(path, rows, fields):
    with Path(path).open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(rows)


def paired_contrasts(records):
    """Only pair four renderer/track cells on their exact common target IDs."""
    grouped = {}
    for cell, per in records:
        key = (cell['scene'], cell['budget'], cell['pose_source'], cell['seed'])
        grouped.setdefault(key, {})[(cell['track'], cell['renderer'])] = per
    result = []
    combos = [('reconstruction', 'nerfacto'), ('reconstruction', 'splatfacto'),
              ('heldout', 'nerfacto'), ('heldout', 'splatfacto')]
    for key, methods in grouped.items():
        if not all(c in methods for c in combos):
            continue
        stems = sorted(set.intersection(*(set(methods[c]) for c in combos)))
        if not stems:
            continue
        nr, sr, nh, sh = [statistics.mean(methods[c][s]['dreamsim'] for s in stems) for c in combos]
        base = dict(zip(('scene', 'budget', 'pose_source', 'seed'), key))
        base.update(n_common=len(stems), common_stems=';'.join(stems),
                    reconstruction_splat_minus_nerf=sr-nr, heldout_splat_minus_nerf=sh-nh,
                    nerfacto_target_inclusion=nr-nh, splatfacto_target_inclusion=sr-sh,
                    renderer_by_target_inclusion=(sr-nr)-(sh-nh))
        result.append(base)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--manifest', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--validate-controls', action='store_true', help='Audit every completed saved configuration and seed-matched initialization')
    args = p.parse_args()
    manifest = json.loads(args.manifest.read_text())
    args.output.mkdir(parents=True, exist_ok=True)
    rows, per_rows, records = [], [], []
    for cell in manifest['cells']:
        row = {k: cell[k] for k in AXES}
        row.update(cell_id=cell['cell_id'], n_designated=len(cell['scoring_filenames']), n_scored=0,
                   status='pending', failure_reason='', metric_path='', metric_sha256='', output=cell['output'])
        output = Path(cell['output'])
        metric = output / 'evaluation/metrics_dreamsim.json'
        failure = output / 'cell_failed.json'
        if metric.exists():
            payload = json.loads(metric.read_text())
            per = {r['image_stem']: r for r in payload['per_image']}
            designated = {Path(n).stem for n in cell['scoring_filenames']}
            if len(per) != payload['num_images'] or len(per) != len(payload['per_image']):
                raise ValueError(f'Duplicate or inconsistent scored identities: {cell["cell_id"]}')
            if not per or not set(per) <= designated:
                raise ValueError(f'Unexpected/missing target identities: {cell["cell_id"]}')
            if payload['aggregate']['dreamsim_type'] != 'open_clip_vitb32' or payload['aggregate']['dreamsim_version'] != '0.2.1':
                raise ValueError('Primary metric type/version differs')
            preflight = json.loads((output / 'preflight.json').read_text())
            if preflight['track'] != cell['track'] or preflight['seed'] != cell['seed'] or preflight['pose_source'] != cell['pose_source']:
                raise ValueError('Cell identity differs from runtime provenance')
            if preflight['renderer'] != cell['renderer'] or preflight['iterations'] != cell['iterations'] or payload['step'] != cell['iterations']-1:
                raise ValueError('Renderer/training budget/checkpoint differs from production plan')
            expected_runner = cell.get('expected_runner_sha256') or manifest.get('source_snapshot', {}).get('sha256', {}).get('paper1_v2_run.py')
            if expected_runner and preflight['runner_sha256'] != expected_runner:
                raise ValueError('Runtime runner differs from frozen production source')
            training = json.loads((output / 'training_complete.json').read_text())
            config_path = Path(training['config'])
            if sha(config_path) != payload['config_sha256'] or sha(config_path) != training['config_sha256']:
                raise ValueError('Final metric/training configuration hash differs')
            row.update(status='complete', n_scored=len(per), metric_path=str(metric), metric_sha256=sha(metric),
                       config_path=str(config_path), config_sha256=payload['config_sha256'])
            for name in METRICS:
                vals = [float(v[name]) for v in per.values()]
                if not all(math.isfinite(v) for v in vals):
                    raise ValueError('Non-finite score')
                mean, std = statistics.mean(vals), statistics.pstdev(vals)
                if abs(mean - payload['aggregate'][name]) > 1e-7 or abs(std - payload['aggregate'][name+'_std']) > 1e-7:
                    raise ValueError('Raw aggregate does not reproduce')
                row[name], row[name+'_view_std'] = mean, std
            for stem, item in per.items():
                per_rows.append(dict(row, **{k: item[k] for k in (*METRICS, 'image_stem', 'width', 'height',
                                     'source_sha256', 'ground_truth_sha256', 'prediction_sha256')}))
            records.append((cell, per))
        elif failure.exists():
            failed = json.loads(failure.read_text())
            row.update(status=failed.get('status', 'failed'), failure_reason=failed.get('error', 'Recorded cell failure'))
        elif (output / 'preflight.json').exists():
            row['status'] = 'running_or_interrupted'
        row['coverage'] = row['n_scored']/row['n_designated']
        rows.append(row)
    fields = list(AXES) + ['cell_id', 'status', 'n_scored', 'n_designated', 'coverage'] + list(METRICS) + \
             [m+'_view_std' for m in METRICS] + ['failure_reason', 'metric_path', 'metric_sha256', 'output', 'config_path', 'config_sha256']
    csv_write(args.output / 'summary.csv', rows, fields)
    csv_write(args.output / 'per_image.csv', per_rows, list(AXES)+['cell_id','image_stem']+list(METRICS)+
              ['width','height','source_sha256','ground_truth_sha256','prediction_sha256','metric_path','metric_sha256'])
    # Six-cell common support is computed independently at each capture/budget/
    # track/seed. Do not emit a misleading 'complete comparison' with fewer cells.
    groups = {}
    for cell, per in records:
        key = tuple(cell[k] for k in ('scene', 'budget', 'track', 'seed'))
        groups.setdefault(key, []).append((cell, per))
    common_rows = []
    for group in groups.values():
        if len(group) != 6:
            continue
        stems = sorted(set.intersection(*(set(per) for _, per in group)))
        if not stems:
            continue
        for stem in stems:
            # Native pixel content must match, not just the image stem.
            hashes = {per[stem]['ground_truth_sha256'] for _, per in group}
            grids = {(per[stem]['width'], per[stem]['height']) for _, per in group}
            if len(hashes) != 1 or len(grids) != 1:
                raise ValueError('Common-support reference pixels differ across cells')
        for cell, per in group:
            row = {k: cell[k] for k in AXES}
            row.update(n_scored=len(stems), n_designated=len(cell['scoring_filenames']), common_stems=';'.join(stems))
            row.update({m: statistics.mean(per[s][m] for s in stems) for m in METRICS})
            common_rows.append(row)
    csv_write(args.output / 'common_support.csv', common_rows, list(AXES)+['n_scored','n_designated']+list(METRICS)+['common_stems'])
    contrasts = paired_contrasts(records)
    csv_write(args.output / 'paired_contrasts.csv', contrasts, ['scene','budget','pose_source','seed','n_common',
        'reconstruction_splat_minus_nerf','heldout_splat_minus_nerf','nerfacto_target_inclusion',
        'splatfacto_target_inclusion','renderer_by_target_inclusion','common_stems'])
    states = {s: sum(r['status'] == s for r in rows) for s in sorted({r['status'] for r in rows})}
    snapshot = dict(expected_cells=len(rows), status_counts=states, source_manifest_sha256=sha(args.manifest),
                    all_cells_accounted=all(r['status'] in ('complete','calibration_failed','runtime_failed') for r in rows),
                    complete_metric_cells=len(records), paired_contrast_groups=len(contrasts),
                    statistical_scope='descriptive paired within-capture effects; views/seeds are not independent sites')
    (args.output / 'collection_status.json').write_text(json.dumps(snapshot, indent=2)+'\n')
    if args.validate_controls and records:
        audit = Path(manifest['source_snapshot']['path'])/'paper1_v2_audit_controls.py'
        command = [sys.executable, str(audit)]
        for cell, _ in records:
            command += ['--run', cell['output']]
        command += ['--output', str(args.output/'controls_verified.json')]
        subprocess.run(command, check=True)
    print(json.dumps(snapshot, indent=2))


if __name__ == '__main__':
    main()
