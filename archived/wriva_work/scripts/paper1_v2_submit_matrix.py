#!/usr/bin/env python3
"""Plan or submit the fixed 216-cell study, with immutable renderer source snapshot.

Default: write plan only. --submit requires a passed GPU smoke receipt or an
afterok dependency on the bounded smoke. No old result/output is overwritten.
"""
from __future__ import annotations
import argparse
import datetime
import hashlib
import itertools
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys

from paper1_v2_batch_env import batch_environment

REPO = Path(__file__).resolve().parents[2]
SCRIPT_DIR = Path(__file__).resolve().parent


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2)+'\n')


def plan(root, run_tag):
    cells = []
    for scene, budget, track, pose, renderer, seed in itertools.product(
        ('t02', 't04'), (100, 90, 75), ('reconstruction', 'heldout'),
        ('wriva', 'colmap', 'vggt'), ('nerfacto', 'splatfacto'), (42, 43, 44)):
        base = root / 'splits' / scene / track / str(budget)
        original = json.loads((base / 'transforms.json').read_text())
        pack = base if pose == 'wriva' else root / 'calibration' / scene / str(budget) / pose / track
        ident = f'{scene}_{budget}_{track}_{pose}_{renderer}_seed{seed}'
        cells.append(dict(cell_id=ident, scene=scene, budget=budget, track=track,
            pose_source=pose, renderer=renderer, seed=seed, iterations=30000,
            pack=str(pack), reference_pack=str(base), output=str(root/'training'/run_tag/ident),
            scoring_filenames=original['test_filenames'], reference_transforms_sha256=sha(base/'transforms.json')))
    assert len(cells) == len({c['cell_id'] for c in cells}) == 216
    return dict(schema_version=2, run_tag=run_tag, captures=['t02','t04'], independent_sites=1,
        tracks=['reconstruction','heldout'], budgets=[100,90,75], seeds=[42,43,44],
        renderers=['nerfacto','splatfacto'], pose_sources=['wriva','colmap','vggt'],
        calibration_protocol='same budget-available support+fixed targets/validation for both renderer tracks',
        primary_task='scene recreation; target-inclusion control on the exact same designated images',
        subset_protocol='geometry FPS distributed nested non-evaluation pool; all targets train in recreation',
        source_snapshot=None, cells=cells)


def worker(manifest_path, pose, index):
    manifest = json.loads(manifest_path.read_text())
    cells = [c for c in manifest['cells'] if c['pose_source'] == pose]
    cell = cells[index]
    out = Path(cell['output'])
    if (out/'evaluation/metrics_dreamsim.json').exists():
        print('Already complete:', cell['cell_id'])
        return
    if out.exists():
        raise RuntimeError(f'Refusing partial/existing cell; preserve and version retry: {out}')
    source = Path(manifest['source_snapshot']['path'])
    for filename, expected in manifest['source_snapshot']['sha256'].items():
        if sha(source/filename) != expected:
            raise RuntimeError(f'Frozen source changed: {filename}')
    pack = Path(cell['pack'])
    if pose != 'wriva':
        calibration = pack.parent
        pointer = calibration/'recovery_pointer.json'
        if pointer.exists():
            calibration = Path(json.loads(pointer.read_text())['selected_output'])
            pack = calibration/cell['track']
        failed = calibration/'calibration_failed.json'
        complete = calibration/'calibration_complete.json'
        reason = None
        if failed.exists():
            reason = json.loads(failed.read_text()).get('error', 'Calibration failed')
        elif not complete.exists():
            reason = 'Calibration job ended without a completed solution'
        elif not json.loads(complete.read_text())['exports'][cell['track']]['runnable']:
            reason = 'Calibration has no usable train/validation/scored set; see coverage ledger'
        if reason:
            out.mkdir(parents=True)
            write(out/'cell_failed.json', dict(status='calibration_failed', error=reason,
                  cell_id=cell['cell_id'], calibration=str(calibration)))
            print(reason)
            return
    reference = json.loads((Path(cell['reference_pack'])/'transforms.json').read_text())
    variant = json.loads((pack/'transforms.json').read_text())
    if variant.get('paper1_normalization') != reference.get('paper1_normalization'):
        raise ValueError('Calibration variants must share frozen reference normalization')
    # Calibration changes camera parameters, never canonical image bytes.
    for f in variant['frames']:
        if sha(pack/f['file_path']) != sha(Path(cell['reference_pack'])/f['file_path']):
            raise ValueError('Calibration variant changed canonical RGB bytes')
    cmd = [sys.executable, str(source/'paper1_v2_run.py'), '--pack', str(pack),
           '--output', str(out), '--renderer', cell['renderer'], '--track', cell['track'],
           '--pose-source', pose, '--seed', str(cell['seed']), '--iterations', str(cell['iterations']),
           '--nerf-implementation', 'tcnn', '--execute']
    try:
        subprocess.run(cmd, check=True)
    except Exception as exc:
        out.mkdir(parents=True, exist_ok=True)
        write(out/'cell_failed.json', dict(status='runtime_failed', error=repr(exc),
              cell_id=cell['cell_id'], slurm_job_id=os.environ.get('SLURM_JOB_ID')))
        raise


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, default=Path('/scratch/qzf7nj/wriva/paper1_v2'))
    p.add_argument('--manifest', type=Path, default=REPO/'papers/paper1/experiment_manifest_v2.json')
    p.add_argument('--run-tag', default='canonical_spatial_v2a')
    p.add_argument('--submit', action='store_true')
    p.add_argument('--smoke-job', help='Required afterok smoke job for submission')
    p.add_argument('--account', default='ml_at_uva')
    p.add_argument('--partitions', default='gpu,interactive')
    p.add_argument('--constraint', default='a6000|a40|a100|rtx_3090')
    p.add_argument('--worker-pose', choices=['wriva','colmap','vggt'])
    p.add_argument('--worker-index', type=int)
    args = p.parse_args()
    args.manifest = args.manifest.resolve()
    if args.worker_pose:
        try:
            worker(args.manifest, args.worker_pose, args.worker_index)
        except Exception as exc:
            manifest = json.loads(args.manifest.read_text())
            cell = [c for c in manifest['cells'] if c['pose_source'] == args.worker_pose][args.worker_index]
            out = Path(cell['output'])
            # A preflight failure has no output yet. Record it without changing
            # any existing completed, partial, or failed result directory.
            if not out.exists():
                out.mkdir(parents=True)
                write(out/'cell_failed.json', dict(status='runtime_failed', error=repr(exc),
                      cell_id=cell['cell_id'], phase='preflight'))
            raise
        return
    receipt = REPO/'papers/paper1/training_submissions_v2.json'
    if receipt.exists():
        raise SystemExit(f'Existing submission receipt {receipt}; refusing duplicate submissions')
    manifest = plan(args.root.resolve(), args.run_tag)
    if not args.submit:
        write(args.manifest, manifest)
        print(f'Wrote {len(manifest["cells"])} planned cells; no jobs submitted.')
        return
    if not args.smoke_job:
        raise SystemExit('--submit requires --smoke-job (afterok dependency)')
    verification = args.root/'smoke_verified.json'
    verified = json.loads(verification.read_text())
    if verified.get('status') != 'verified' or not verified.get('passed'):
        raise SystemExit('Successful two-renderer integration verification required')
    for name, expected in verified['source_sha256'].items():
        if sha(SCRIPT_DIR/name) != expected:
            raise SystemExit(f'Current source differs from the verified smoke: {name}')
    calibrations = json.loads((REPO/'papers/paper1/calibration_submissions_v2.json').read_text())
    source = args.root/'source_snapshots'/args.run_tag
    if source.exists():
        raise SystemExit(f'Refusing existing frozen source directory: {source}')
    source.mkdir(parents=True)
    names = ['paper1_v2_run.py','paper1_v2_evaluate.py','paper1_v2_dreamsim.py',
             'paper1_v2_submit_matrix.py','paper1_v2_collect.py','paper1_v2_audit_controls.py',
             'paper1_v2_batch_env.py']
    for filename in names:
        shutil.copy2(SCRIPT_DIR/filename, source/filename)
    manifest['source_snapshot'] = dict(path=str(source), sha256={n:sha(source/n) for n in names})
    write(args.manifest, manifest)
    logs = args.root/'logs'
    logs.mkdir(exist_ok=True)
    script = source/'train_array.slurm'
    python = '/home/qzf7nj/.conda/envs/ns2/bin/python'
    command = shlex.join([python, str(source/'paper1_v2_submit_matrix.py'), '--manifest',
                         str(args.manifest), '--worker-pose'])
    script.write_text('#!/bin/bash\n' + batch_environment(python)
        + command + ' "$1" --worker-index "$SLURM_ARRAY_TASK_ID"\n')
    jobs = {}
    for pose in ('wriva','colmap','vggt'):
        limit = 4 if pose == 'wriva' else 2
        dependency = 'afterok:' + str(args.smoke_job)
        if pose != 'wriva':
            ids = calibrations.get(pose+'_dependency_job_ids')
            if ids is None:
                ids = [calibrations[pose+'_array_job_id']]
            dependency += ',afterany:' + ':'.join(ids)
        cmd = ['sbatch','--parsable','--account',args.account,'--partition',args.partitions,
               '--constraint',args.constraint,'--gres','gpu:1','--cpus-per-task','4','--mem','32G',
               '--time','04:00:00','--array',f'0-71%{limit}','--dependency',dependency,
               '--job-name',f'p1v2_{pose}','--output',str(logs/f'train_{pose}_%A_%a.out'),
               '--error',str(logs/f'train_{pose}_%A_%a.err'),str(script),pose]
        job = subprocess.check_output(cmd,text=True).strip().split(';')[0]
        jobs[pose] = dict(array_job_id=job, cells=72, concurrency=limit, dependency=dependency, command=cmd)
        # Save each submitted ID immediately, even if a later submission fails.
        write(receipt, dict(submitted_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
                            manifest=str(args.manifest),manifest_sha256=sha(args.manifest),jobs=jobs))
    collector = source/'collect.slurm'
    collector.write_text('#!/bin/bash\nset -euo pipefail\nexport PYTHONNOUSERSITE=1\n' + shlex.join([python,
        str(source/'paper1_v2_collect.py'),'--manifest',str(args.manifest),
        '--output',str(REPO/'papers/paper1/results_v2'),'--validate-controls'])+'\n' +
        shlex.join([python,str(REPO/'wriva_work/scripts/paper1_v2_collect_calibration.py'),
                    '--output-dir',str(REPO/'papers/paper1/results_v2'),
                    '--receipt',str(REPO/'papers/paper1/calibration_submissions_v2.json')])+'\n' +
        shlex.join([python,str(REPO/'papers/paper1/build_canonical_review.py')])+'\n' +
        shlex.join([python,str(REPO/'papers/paper1/build_publication.py'),'--compile'])+'\n')
    dep = 'afterany:' + ':'.join(j['array_job_id'] for j in jobs.values())
    job = subprocess.check_output(['sbatch','--parsable','--account',args.account,'--partition','standard',
        '--cpus-per-task','2','--mem','8G','--time','00:30:00','--dependency',dep,
        '--job-name','p1v2_collect','--output',str(logs/'collect_%j.out'),str(collector)],text=True).strip().split(';')[0]
    rec = json.loads(receipt.read_text()); rec['collector_job_id'] = job
    write(receipt,rec)
    print(json.dumps(rec,indent=2))


if __name__ == '__main__':
    main()
