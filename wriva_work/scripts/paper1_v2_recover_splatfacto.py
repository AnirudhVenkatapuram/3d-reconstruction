#!/usr/bin/env python3
"""Retry only the 90 Ninja-environment Splat failures, preserving scientific code.

A production-environment 700-step smoke and two complete canaries gate the rest.
All outputs and launcher snapshots are new; historical attempts stay untouched.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import traceback
from paper1_v2_batch_env import DEFAULT_PYTHON, batch_environment

RUNTIME=('paper1_v2_run.py','paper1_v2_evaluate.py','paper1_v2_dreamsim.py')


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def read(path):return json.loads(Path(path).read_text())
def write(path,data):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(data,indent=2)+'\n')


def load(receipt_path):
    receipt=read(receipt_path)
    assert sha(receipt['manifest'])==receipt['manifest_sha256'],'Recovery manifest changed'
    manifest=read(receipt['manifest'])
    for name,digest in receipt['launcher_source']['sha256'].items():
        assert sha(Path(receipt['launcher_source']['path'])/name)==digest,'Recovery launcher changed'
    for name,digest in manifest['source_snapshot']['sha256'].items():
        assert sha(Path(manifest['source_snapshot']['path'])/name)==digest,'Original frozen runtime changed'
    return receipt,manifest


def probe_tools():
    expected=Path(DEFAULT_PYTHON).parent/'ninja';actual=shutil.which('ninja')
    assert actual and Path(actual).resolve()==expected.resolve(),(actual,str(expected))
    assert os.environ.get('PYTHONNOUSERSITE')=='1'
    return dict(ninja=actual,ninja_version=subprocess.check_output([actual,'--version'],text=True).strip(),
                python=sys.executable,path=os.environ['PATH'],python_no_user_site=os.environ['PYTHONNOUSERSITE'])


def validate_pack(cell):
    old=Path(cell['prior_attempt_output']);old_preflight=read(old/'preflight.json')
    assert sha(old/'preflight.json')==cell['prior_attempt_preflight_sha256']
    assert sha(old/'cell_failed.json')==cell['prior_attempt_failure_sha256']
    pack=Path(cell['pack'])
    assert sha(pack/'transforms.json')==cell['expected_pack_transforms_sha256']==old_preflight['transforms_sha256']
    for image in old_preflight['images']:
        assert sha(pack/image['file_path'])==image['sha256'],'Original training/evaluation pixels changed'
    assert cell['renderer']=='splatfacto' and cell['iterations']==30000


def worker(receipt_path,group):
    receipt,manifest=load(receipt_path);assert read(receipt['smoke_verified'])['passed']
    index=receipt['groups'][group][int(os.environ['SLURM_ARRAY_TASK_ID'])]
    cell=manifest['cells'][index];validate_pack(cell)
    write(Path(receipt['stage'])/'tool_probes'/f'{cell["cell_id"]}.json',probe_tools())
    if group=='remaining':assert read(receipt['canaries_verified'])['passed']
    pose=cell['pose_source'];local=[c['cell_id'] for c in manifest['cells'] if c['pose_source']==pose].index(cell['cell_id'])
    source=Path(manifest['source_snapshot']['path'])
    subprocess.run([sys.executable,str(source/'paper1_v2_submit_matrix.py'),'--manifest',receipt['manifest'],
                    '--worker-pose',pose,'--worker-index',str(local)],check=True)


def validate_result(cell,output,iterations,manifest):
    output=Path(output);payload=read(output/'evaluation/metrics_dreamsim.json');preflight=read(output/'preflight.json')
    assert preflight['runner_sha256']==manifest['source_snapshot']['sha256']['paper1_v2_run.py']
    assert preflight['iterations']==iterations and payload['step']==iterations-1
    assert preflight['pose_source']==cell['pose_source'] and preflight['seed']==cell['seed'] and preflight['track']==cell['track']
    assert payload['evaluator_sha256']==manifest['source_snapshot']['sha256']['paper1_v2_evaluate.py']
    assert payload['dreamsim_source']['script_sha256']==manifest['source_snapshot']['sha256']['paper1_v2_dreamsim.py']
    assert payload['aggregate']['dreamsim_type']=='open_clip_vitb32' and payload['aggregate']['dreamsim_version']=='0.2.1'
    expected={Path(n).stem for n in cell['scoring_filenames']}
    per=payload['per_image'];assert len(per)==payload['num_images'] and {r['image_stem'] for r in per}<=expected and per
    old=read(Path(cell['prior_attempt_output'])/'initialization.json');new=read(output/'initialization.json')
    assert new==old,'Initial Gaussian tensors differ from the preserved failed attempt'
    old_environment=read(Path(cell['prior_attempt_output'])/'environment.json');environment=read(output/'environment.json')
    assert environment['packages']==old_environment['packages'],'Scientific package versions changed'
    assert environment['sources']==old_environment['sources'],'Nerfstudio implementation changed'
    assert preflight['transforms_sha256']==cell['expected_pack_transforms_sha256']
    for row in per:
        assert all(math.isfinite(float(row[k])) for k in ['dreamsim','psnr','ssim','lpips'])
        assert sha(output/'evaluation/pairs'/f'gt_{row["image_stem"]}.png')==row['ground_truth_sha256']
        assert sha(output/'evaluation/pairs'/f'pred_{row["image_stem"]}.png')==row['prediction_sha256']
    import yaml
    complete=read(output/'training_complete.json')
    current=yaml.load(Path(complete['config']).read_text(),Loader=yaml.Loader)
    original=yaml.load((Path(cell['prior_attempt_output'])/'requested_config.yml').read_text(),Loader=yaml.Loader)
    assert vars(current.pipeline.model)==vars(original.pipeline.model),'Renderer scientific controls changed'
    assert current.pipeline.model.camera_optimizer.mode=='off'
    import torch
    ckpt=torch.load(payload['checkpoint'],map_location='cpu',weights_only=False)
    means=[v for k,v in ckpt['pipeline'].items() if k.endswith('gauss_params.means')]
    assert len(means)==1 and len(means[0])>0
    return dict(cell_id=cell['cell_id'],output=str(output),metrics_sha256=sha(output/'evaluation/metrics_dreamsim.json'),
                scored=len(per),iterations=iterations,initial_gaussians=new['count'],final_gaussians=len(means[0]),
                initialization_identical=True,scientific_runtime_identical=True,
                refinement_schedule_crossed=iterations>600)


def smoke(receipt_path):
    receipt,manifest=load(receipt_path);cell=manifest['cells'][receipt['smoke_cell_index']];validate_pack(cell)
    write(Path(receipt['stage'])/'smoke_batch_environment.json',probe_tools())
    runner=Path(manifest['source_snapshot']['path'])/'paper1_v2_run.py'
    subprocess.run([sys.executable,str(runner),'--pack',cell['pack'],'--output',receipt['smoke_output'],
                    '--renderer','splatfacto','--pose-source',cell['pose_source'],'--track',cell['track'],
                    '--seed',str(cell['seed']),'--iterations','700','--execute'],check=True)


def verify(receipt_path,kind):
    receipt,manifest=load(receipt_path)
    if kind=='smoke':
        cell=manifest['cells'][receipt['smoke_cell_index']]
        rows=[validate_result(cell,receipt['smoke_output'],700,manifest)];path=receipt['smoke_verified']
        assert rows[0]['refinement_schedule_crossed']
    else:
        rows=[validate_result(manifest['cells'][i],manifest['cells'][i]['output'],30000,manifest) for i in receipt['groups']['canaries']]
        path=receipt['canaries_verified']
    write(path,dict(passed=True,kind=kind,manifest_sha256=receipt['manifest_sha256'],results=rows,
                    scope='Execution gate; smoke is excluded from scientific results'))
    print(json.dumps(dict(passed=True,kind=kind,output=path)))


def guard(receipt_path,kind):
    receipt,manifest=load(receipt_path);gate=receipt['smoke_verified' if kind=='smoke' else 'canaries_verified']
    if Path(gate).is_file() and read(gate).get('passed'):return
    names=['canaries','verify_canaries','remaining'] if kind=='smoke' else ['remaining']
    ids=[str(receipt['jobs'][name]['job_id']) for name in names]
    subprocess.run(['scancel',*ids],check=False)
    write(Path(receipt['stage'])/f'{kind}_gate_failed.json',dict(passed=False,cancelled_jobs=ids,gate=gate,
         reason='Verification failed; dependent training cancelled instead of repeating a renderer-wide error'))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--receipt',type=Path,required=True)
    p.add_argument('--action',choices=['smoke','verify_smoke','worker','verify_canaries','guard_smoke','guard_canaries'],required=True)
    p.add_argument('--group',choices=['canaries','remaining'])
    args=p.parse_args()
    try:
        if args.action=='smoke':smoke(args.receipt)
        elif args.action=='verify_smoke':verify(args.receipt,'smoke')
        elif args.action=='verify_canaries':verify(args.receipt,'canaries')
        elif args.action=='worker':worker(args.receipt,args.group)
        else:guard(args.receipt,args.action.removeprefix('guard_'))
    except Exception as exc:
        receipt=read(args.receipt);write(Path(receipt['stage'])/f'{args.action}_failure_{os.environ.get("SLURM_JOB_ID","local")}.json',
             dict(passed=False,action=args.action,error=repr(exc),traceback=traceback.format_exc()))
        raise

if __name__=='__main__':main()
