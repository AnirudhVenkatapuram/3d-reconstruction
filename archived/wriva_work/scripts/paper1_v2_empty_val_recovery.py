#!/usr/bin/env python3
"""Versioned t04 COLMAP renderer recovery; empty validation remains empty.

No camera estimation, split reassignment, or original-run modification. Production
submission is deliberately separate from this planner and bounded smoke helper.
"""
import argparse
import copy
import hashlib
import json
from pathlib import Path
import shlex
import shutil
import subprocess
import sys

from paper1_v2_batch_env import batch_environment

REPO = Path('/sfs/gpfs/tardis/home/qzf7nj/nerf/github/jhapl-nerf')
ROOT = Path('/scratch/qzf7nj/wriva/paper1_v2')
TAG = '20261027_t04_colmap_empty_val_v1'


def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2) + '\n')


def prepare():
    oldpath = REPO/'papers/paper1/experiment_manifest_v2.json'
    old = json.loads(oldpath.read_text())
    location = ROOT/'recovery'/TAG
    if location.exists(): raise RuntimeError(f'Refusing existing recovery plan {location}')
    snapshot = location/'source_snapshot';snapshot.mkdir(parents=True)
    scripts = REPO/'wriva_work/scripts'
    files = ['paper1_v2_run_empty_val.py','paper1_v2_empty_val_recovery.py','paper1_v2_batch_env.py']
    for name in files: shutil.copyfile(scripts/name,snapshot/name)
    for name in ['paper1_v2_evaluate.py','paper1_v2_dreamsim.py','paper1_v2_audit_controls.py']:
        original=Path(old['source_snapshot']['path'])/name
        assert sha(original)==old['source_snapshot']['sha256'][name]
        shutil.copyfile(original,snapshot/name)
    source = dict(path=str(snapshot),sha256={p.name:sha(p) for p in snapshot.iterdir()})
    cells=[]
    for original in old['cells']:
        if original['scene']!='t04' or original['pose_source']!='colmap': continue
        c=copy.deepcopy(original);c['original_output']=c['output'];c['retry_of']=c['cell_id'];c['original_cell_id']=c['cell_id']
        c['output']=str(ROOT/'training'/TAG/c['cell_id'])
        pack=Path(c['pack']);d=json.loads((pack/'transforms.json').read_text())
        assert d['train_filenames'] and d['test_filenames'] and d['val_filenames']==[]
        assert len(d['test_filenames'])==3 and len(c['scoring_filenames'])==30
        c.update(expected_runner_sha256=source['sha256']['paper1_v2_run_empty_val.py'],
                 expected_pack_sha256=sha(pack/'transforms.json'),
                 expected_calibration_complete_sha256=sha(pack.parent/'calibration_complete.json'),
                 runtime_counts={k:len(d[f'{k}_filenames']) for k in ['train','val','test']},
                 recovery_reason='skipped_validation_guard: native renderer supports explicit empty validation',
                 available_scoring_filenames=d['test_filenames'])
        prior=Path(c['original_output'])/'cell_failed.json'
        if prior.exists(): c['original_failure_sha256']=sha(prior)
        cells.append(c)
    assert len(cells)==36 and len({c['cell_id'] for c in cells})==36
    manifest=dict(schema_version=2,run_tag=TAG,original_manifest=str(oldpath),original_manifest_sha256=sha(oldpath),
                  captures=['t04'],independent_sites=1,tracks=['reconstruction','heldout'],budgets=[100,90,75],
                  seeds=[42,43,44],renderers=['nerfacto','splatfacto'],pose_sources=['colmap'],
                  source_snapshot=source,expected_runner_sha256=source['sha256']['paper1_v2_run_empty_val.py'],
                  validation_policy='explicit empty validation; native trainer skips validation; fixed final checkpoint',
                  calibration_policy='original frozen estimated cameras; original calibration runnable flag ignored in favor of actual train/test checks',
                  scoring_policy='3 available original targets; preserve 30 designated denominator; comparisons only on matched targets',cells=cells)
    path=location/'manifest.json';write(path,manifest)
    write(REPO/'papers/paper1/experiment_manifest_v2_t04_empty_val_recovery_20261027.json',manifest)
    print(path)


def worker(path,index,iterations=None,output=None):
    m=json.loads(path.read_text());c=m['cells'][index];snapshot=Path(m['source_snapshot']['path'])
    for name,expected in m['source_snapshot']['sha256'].items():
        if sha(snapshot/name)!=expected: raise RuntimeError(f'Frozen recovery source changed: {name}')
    pack=Path(c['pack']);out=Path(output or c['output'])
    if out.exists(): raise RuntimeError(f'Refusing existing recovery output {out}')
    if sha(pack/'transforms.json')!=c['expected_pack_sha256']: raise RuntimeError('Calibration cameras changed')
    if sha(pack.parent/'calibration_complete.json')!=c['expected_calibration_complete_sha256']: raise RuntimeError('Calibration provenance changed')
    d=json.loads((pack/'transforms.json').read_text())
    if not d['train_filenames'] or not d['test_filenames'] or d['val_filenames']!=[]: raise RuntimeError('Unexpected recovery split')
    if c['track']=='heldout' and set(d['train_filenames'])&set(d['test_filenames']): raise RuntimeError('Scoring target in held-out training')
    cmd=[sys.executable,str(snapshot/'paper1_v2_run_empty_val.py'),'--pack',str(pack),'--output',str(out),
         '--renderer',c['renderer'],'--track',c['track'],'--pose-source','colmap','--seed',str(c['seed']),
         '--iterations',str(iterations or c['iterations']),'--nerf-implementation','tcnn','--execute']
    try: subprocess.run(cmd,check=True)
    except Exception as exc:
        write(out/'cell_failed.json',dict(status='runtime_failed',cell_id=c['cell_id'],original_output=c['original_output'],error=repr(exc)))
        raise


def smoke(path):
    m=json.loads(path.read_text());idx=next(i for i,c in enumerate(m['cells']) if c['budget']==75 and c['track']=='heldout' and c['renderer']=='nerfacto' and c['seed']==42)
    location=path.parent;out=location/'smoke_nerfacto700'
    script=location/'smoke_nerfacto700.slurm'
    script.write_text('#!/bin/bash\n'+batch_environment()+f'cd {shlex.quote(str(REPO))}\n'+shlex.join([
        '/home/qzf7nj/.conda/envs/ns2/bin/python',str(Path(m['source_snapshot']['path'])/'paper1_v2_empty_val_recovery.py'),
        '--manifest',str(path),'--worker',str(idx),'--iterations','700','--output',str(out)])+'\n')
    cmd=['sbatch','--parsable','--account=ml_at_uva','--partition=gpu,interactive','--gres=gpu:1',
         '--constraint=a6000|a40|a100|rtx_3090','--cpus-per-task=4','--mem=32G','--time=00:20:00',
         '--job-name=p1v2_emptyval_smoke','--output',str(location/'smoke_%j.out'),'--error',str(location/'smoke_%j.err'),str(script)]
    job=subprocess.check_output(cmd,text=True).strip();receipt=dict(job_id=job,manifest=str(path),cell_index=idx,
         output=str(out),iterations=700,expected_scored_count=3,expected_runner_sha256=m['expected_runner_sha256'],submission=cmd)
    write(location/'smoke_submission.json',receipt);write(REPO/'papers/paper1/t04_empty_val_smoke_20261027.json',receipt);print(json.dumps(receipt,indent=2))


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--prepare',action='store_true');p.add_argument('--manifest',type=Path)
    p.add_argument('--worker',type=int);p.add_argument('--iterations',type=int);p.add_argument('--output');p.add_argument('--submit-smoke',action='store_true');a=p.parse_args()
    if a.prepare: prepare()
    elif a.submit_smoke: smoke(a.manifest)
    elif a.worker is not None: worker(a.manifest,a.worker,a.iterations,a.output)
    else: p.error('Select --prepare, --submit-smoke or --worker')


if __name__=='__main__':main()
