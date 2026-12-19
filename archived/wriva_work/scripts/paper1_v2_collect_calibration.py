#!/usr/bin/env python3
"""Read-only status, registration coverage and reference-relative calibration errors.

Position/rotation discrepancies are relative to WRIVA reference calibration;
they are not independently measured ground-truth camera errors. This collector
does not modify calibration outputs, launch jobs, or impute missing targets.
"""
import argparse
import csv
import json
import math
from pathlib import Path
import statistics
import subprocess

from paper1_v2_build_spatial_splits import center, digest, rotation_angle, write_json


def summary(values):
    return dict(count=len(values), mean=statistics.mean(values), median=statistics.median(values), max=max(values)) if values else dict(count=0)


def collect(root):
    rows, bundles = [], []
    for scene in ('t02', 't04'):
        for budget in (100, 90, 75):
            pack = root / 'splits' / scene / 'reconstruction' / str(budget)
            source = json.loads((pack / 'transforms.json').read_text())
            heldout = json.loads((root / 'splits' / scene / 'heldout' / str(budget) / 'transforms.json').read_text())
            reference = {f['file_path']: f for f in source['frames']}
            support = set(heldout['train_filenames'])
            scored, val = set(source['test_filenames']), set(source['val_filenames'])
            scale = float(source['paper1_normalization']['scale'])
            for pose in ('colmap', 'vggt'):
                out = root / 'calibration' / scene / str(budget) / pose
                record = dict(scene=scene, budget=budget, pose=pose, output=str(out))
                recovery = out.parent / 'vggt_a10080_retry'
                if pose == 'vggt' and recovery.exists():
                    recovery_status = 'complete' if (recovery/'calibration_complete.json').exists() else 'failed' if (recovery/'calibration_failed.json').exists() else 'started'
                    record['recovery_attempt'] = dict(path=str(recovery), status=recovery_status)
                    if (recovery/'calibration_failed.json').exists():
                        record['recovery_attempt']['failure'] = json.loads((recovery/'calibration_failed.json').read_text())
                if (out / 'recovery_pointer.json').exists():
                    record['recovery_pointer'] = str(out / 'recovery_pointer.json')
                    out = Path(json.loads((out / 'recovery_pointer.json').read_text())['selected_output'])
                    record['selected_output'] = str(out)
                record['source_transforms_sha256'] = digest(pack / 'transforms.json')
                record['heldout_source_transforms_sha256'] = digest(root / 'splits' / scene / 'heldout' / str(budget) / 'transforms.json')
                if not (out / 'calibration_complete.json').exists():
                    fail = out / 'calibration_failed.json'
                    start = out / 'calibration_started.json'
                    record['status'] = 'failed' if fail.exists() else 'running' if start.exists() else 'not_started'
                    if fail.exists():
                        record['failure'] = json.loads(fail.read_text())
                    bundles.append(record)
                    continue
                complete = json.loads((out / 'calibration_complete.json').read_text())
                estimated = {f['file_path']: f for f in json.loads((out / 'reconstruction' / 'transforms.json').read_text())['frames']}
                part_rows = []
                for name, ref in reference.items():
                    split = 'scored' if name in scored else 'validation' if name in val else 'support'
                    row = dict(scene=scene, budget=budget, pose=pose, image=name, split=split, registered=name in estimated,
                               nearest_support_position_m=min(math.dist(center(ref), center(reference[n])) / scale for n in support),
                               nearest_support_orientation_deg=min(rotation_angle(ref, reference[n]) * 180 / math.pi for n in support),
                               position_discrepancy_m='', orientation_discrepancy_deg='')
                    if name in estimated:
                        row['position_discrepancy_m'] = math.dist(center(ref), center(estimated[name])) / scale
                        row['orientation_discrepancy_deg'] = rotation_angle(ref, estimated[name]) * 180 / math.pi
                    part_rows.append(row)
                rows.extend(part_rows)
                record.update(status='complete', designated_count=len(reference), registered_count=len(estimated),
                              designated_scored_count=len(scored), registered_scored_count=len(scored & set(estimated)),
                              scoring_coverage=len(scored & set(estimated)) / len(scored), runtime_seconds=complete['total_seconds'],
                              slurm_job_id=complete.get('slurm_job_id'), errors_by_split={},
                              calibration_complete_sha256=digest(out / 'calibration_complete.json'),
                              estimated_transforms_sha256=digest(out / 'reconstruction' / 'transforms.json'),
                              calibration_runner_sha256=complete.get('runner_sha256'),
                              track_coverage={track: info['coverage'] for track, info in complete['exports'].items()},
                              replication_policy='One calibration bundle; reconstruction/heldout track copies are not independent replicates')
                for split in ('support', 'validation', 'scored'):
                    registered = [r for r in part_rows if r['split'] == split and r['registered']]
                    record['errors_by_split'][split] = dict(position_discrepancy_m=summary([r['position_discrepancy_m'] for r in registered]),
                                                           orientation_discrepancy_deg=summary([r['orientation_discrepancy_deg'] for r in registered]))
                bundles.append(record)
    return rows, dict(reference_policy='All discrepancies are relative to WRIVA calibration, not independently measured camera truth.', bundles=bundles)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, default=Path('/scratch/qzf7nj/wriva/paper1_v2'))
    p.add_argument('--output-dir', type=Path, required=True)
    p.add_argument('--receipt', type=Path)
    a = p.parse_args()
    rows, result = collect(a.root)
    if a.receipt:
        receipt = json.loads(a.receipt.read_text())
        ids = [receipt['colmap_array_job_id']] + receipt.get('vggt_dependency_job_ids', [])
        result['slurm_accounting'] = subprocess.run(['sacct', '-j', ','.join(ids), '--format=JobID,State,ExitCode,Elapsed,MaxRSS', '-P'], capture_output=True, text=True).stdout
    a.output_dir.mkdir(parents=True, exist_ok=True)
    write_json(a.output_dir / 'calibration_status.json', result)
    if rows:
        with (a.output_dir / 'calibration_reference_discrepancies.csv').open('w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    print(json.dumps([{k: b[k] for k in ('scene', 'budget', 'pose', 'status')} | {k: b[k] for k in ('registered_count', 'designated_count', 'registered_scored_count', 'designated_scored_count') if k in b} for b in result['bundles']], indent=2))


if __name__ == '__main__':
    main()
