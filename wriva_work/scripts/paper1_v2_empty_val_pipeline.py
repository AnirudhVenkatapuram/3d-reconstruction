#!/usr/bin/env python3
"""Durable smoke/canary gates for the 36 empty-validation renderer retries."""
import argparse
import copy
import json
import math
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
import traceback
from paper1_v2_batch_env import batch_environment, DEFAULT_PYTHON
from paper1_v2_empty_val_recovery import sha,write


def read(p):return json.loads(Path(p).read_text())


def validate(c,out,steps,m):
    out=Path(out);pre=read(out/'preflight.json');metrics=read(out/'evaluation/metrics_dreamsim.json')
    assert pre['runner_sha256']==c['expected_runner_sha256']==m['expected_runner_sha256']
    assert pre['iterations']==steps and metrics['step']==steps-1
    assert pre['counts']==c['runtime_counts'] and pre['counts']['val']==0 and pre['counts']['test']==3
    assert pre['transforms_sha256']==c['expected_pack_sha256']
    assert pre['renderer']==c['renderer'] and pre['seed']==c['seed'] and pre['track']==c['track']
    assert pre['train_eval_overlap']==(3 if c['track']=='reconstruction' else 0)
    assert metrics['evaluator_sha256']==m['source_snapshot']['sha256']['paper1_v2_evaluate.py']
    assert metrics['dreamsim_source']['script_sha256']==m['source_snapshot']['sha256']['paper1_v2_dreamsim.py']
    assert metrics['aggregate']['dreamsim_type']=='open_clip_vitb32' and metrics['aggregate']['dreamsim_version']=='0.2.1'
    stems={Path(n).stem for n in c['available_scoring_filenames']};assert len(c['scoring_filenames'])==30
    assert len(metrics['per_image'])==metrics['num_images']==3 and {x['image_stem'] for x in metrics['per_image']}==stems
    from PIL import Image
    import numpy as np
    for row in metrics['per_image']:
        assert all(math.isfinite(float(row[k])) for k in ['dreamsim','psnr','ssim','lpips'])
        name=next(n for n in c['available_scoring_filenames'] if Path(n).stem==row['image_stem'])
        gt=out/'evaluation/pairs'/f'gt_{row["image_stem"]}.png';pred=out/'evaluation/pairs'/f'pred_{row["image_stem"]}.png'
        assert sha(gt)==row['ground_truth_sha256'] and sha(pred)==row['prediction_sha256']
        source=Path(c['pack'])/name;assert sha(source)==row['source_sha256']
        assert np.array_equal(np.asarray(Image.open(gt).convert('RGB')),np.asarray(Image.open(source).convert('RGB')))
    original=read(m['original_manifest']);baseline=next(x for x in original['cells'] if all(x[k]==c[k] for k in ['scene','budget','track','renderer','seed']) and x['pose_source']=='wriva')
    baseline=Path(baseline['output'])
    import yaml
    complete=read(out/'training_complete.json');config=yaml.load(Path(complete['config']).read_text(),Loader=yaml.Loader)
    oldconfig=yaml.load((baseline/'requested_config.yml').read_text(),Loader=yaml.Loader)
    assert vars(config.pipeline.model)==vars(oldconfig.pipeline.model),'Scientific renderer model controls changed'
    assert config.pipeline.model.camera_optimizer.mode=='off'
    assert config.steps_per_eval_batch>steps and config.steps_per_eval_image>steps and config.steps_per_eval_all_images>steps
    env=read(out/'environment.json');oldenv=read(baseline/'environment.json')
    assert env['packages']==oldenv['packages'] and env['sources']==oldenv['sources']
    if c['renderer']=='splatfacto':
        initial=read(out/'initialization.json');assert initial==read(baseline/'initialization.json')
        import torch
        ckpt=torch.load(metrics['checkpoint'],map_location='cpu',weights_only=False)
        means=[v for k,v in ckpt['pipeline'].items() if k.endswith('gauss_params.means')]
        assert len(means)==1 and len(means[0])>0 and torch.isfinite(means[0]).all()
        final_gaussians=len(means[0])
    else:
        backend=read(out/'runtime_backend.json');assert 'field.mlp_base.model' in backend['native_modules'];final_gaussians=None
    return dict(cell_id=c['cell_id'],output=str(out),iterations=steps,scored=3,designated=30,
                counts=pre['counts'],train_eval_overlap=pre['train_eval_overlap'],metrics_sha256=sha(out/'evaluation/metrics_dreamsim.json'),
                model_controls_identical=True,environment_identical=True,canonical_pixels_identical=True,final_gaussians=final_gaussians)


def act(receipt_path,action,group=None):
    r=read(receipt_path);m=read(r['manifest']);assert sha(r['manifest'])==r['manifest_sha256']
    for name,digest in r['launcher_source']['sha256'].items():assert sha(Path(r['launcher_source']['path'])/name)==digest
    stage=Path(r['stage'])
    if action=='verify_smoke':
        assert read(r['global_splat_verified'])['passed'],'Global Splat smoke not verified'
        i=r['smoke_cell_index'];result=validate(m['cells'][i],r['smoke_output'],700,m)
        write(stage/'smoke_verified.json',dict(passed=True,results=[result],global_splat_verified=r['global_splat_verified']))
    elif action=='worker':
        assert read(stage/'smoke_verified.json')['passed']
        if group=='remaining':assert read(stage/'canaries_verified.json')['passed']
        i=r['groups'][group][int(os.environ['SLURM_ARRAY_TASK_ID'])]
        subprocess.run([sys.executable,str(Path(m['source_snapshot']['path'])/'paper1_v2_empty_val_recovery.py'),
                        '--manifest',r['manifest'],'--worker',str(i)],check=True)
    elif action=='verify_canaries':
        results=[validate(m['cells'][i],m['cells'][i]['output'],30000,m) for i in r['groups']['canaries']]
        write(stage/'canaries_verified.json',dict(passed=True,results=results))
    else:
        which=action.removeprefix('guard_');gate=stage/f'{which}_verified.json'
        if gate.exists() and read(gate).get('passed'):return
        names=['canaries','verify_canaries','remaining'] if which=='smoke' else ['remaining']
        ids=[str(r['jobs'][n]) for n in names];subprocess.run(['scancel',*ids],check=False)
        write(stage/f'{which}_gate_failed.json',dict(passed=False,cancelled_jobs=ids))


def submit(manifest):
    m=read(manifest);stage=manifest.parent;receipt=stage/'execution.json'
    if receipt.exists():raise RuntimeError('Refusing existing execution plan')
    source=stage/'pipeline_source';source.mkdir()
    for name in ['paper1_v2_empty_val_pipeline.py','paper1_v2_empty_val_recovery.py','paper1_v2_batch_env.py']:
        shutil.copyfile(Path(__file__).parent/name,source/name)
    smoke=read(stage/'smoke_submission.json');canaries=[i for i,c in enumerate(m['cells']) if c['seed']==42 and ((c['renderer']=='splatfacto' and c['track']=='reconstruction' and c['budget']==100) or(c['renderer']=='nerfacto' and c['track']=='heldout' and c['budget']==75))]
    assert len(canaries)==2
    r=dict(manifest=str(manifest),manifest_sha256=sha(manifest),stage=str(stage),
       launcher_source=dict(path=str(source),sha256={p.name:sha(p) for p in source.iterdir()}),
       smoke_output=smoke['output'],smoke_cell_index=smoke['cell_index'],global_splat_verified='/scratch/qzf7nj/wriva/paper1_v2/recovery/20261027_splat_ninja_v1/smoke_verified.json',
       groups=dict(canaries=canaries,remaining=[i for i in range(36) if i not in canaries]),jobs={'smoke':smoke['job_id'],'global_splat_verify':'22068652'})
    write(receipt,r)
    def queue(name,action,dependency,array=None):
        script=stage/f'{name}.slurm'
        cmd=[DEFAULT_PYTHON,str(source/'paper1_v2_empty_val_pipeline.py'),'--receipt',str(receipt),'--action',action]
        if array:cmd+=['--group',name]
        script.write_text('#!/bin/bash\n'+batch_environment()+shlex.join(cmd)+'\n')
        sb=['sbatch','--parsable','--account=ml_at_uva','--dependency',dependency,'--kill-on-invalid-dep=yes',
            '--job-name',f'p1v2_emptyval_{name}','--output',str(stage/f'{name}_%A_%a.out'),'--error',str(stage/f'{name}_%A_%a.err')]
        if array:sb+=['--partition=gpu,interactive','--gres=gpu:1','--constraint=a6000|a40|a100|rtx_3090','--cpus-per-task=4','--mem=32G','--time=02:00:00','--array',array]
        else:sb+=['--partition=standard','--cpus-per-task=2','--mem=12G','--time=00:15:00']
        job=subprocess.check_output(sb+[str(script)],text=True).strip();r['jobs'][name]=job;write(receipt,r);return job
    v=queue('verify_smoke','verify_smoke',f'afterany:{smoke["job_id"]}:22068652')
    c=queue('canaries','worker',f'afterok:{v}','0-1%2')
    vc=queue('verify_canaries','verify_canaries',f'afterany:{c}')
    queue('remaining','worker',f'afterok:{vc}','0-33%2')
    queue('guard_smoke','guard_smoke',f'afterany:{v}')
    queue('guard_canaries','guard_canaries',f'afterany:{vc}')
    write(Path('/sfs/gpfs/tardis/home/qzf7nj/nerf/github/jhapl-nerf/papers/paper1/t04_empty_val_recovery_execution_20261027.json'),r)
    print(json.dumps(r,indent=2))


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--submit',action='store_true');p.add_argument('--manifest',type=Path)
    p.add_argument('--receipt',type=Path);p.add_argument('--action',choices=['verify_smoke','worker','verify_canaries','guard_smoke','guard_canaries']);p.add_argument('--group');a=p.parse_args()
    if a.submit:submit(a.manifest)
    else:
        try:act(a.receipt,a.action,a.group)
        except Exception as e:
            r=read(a.receipt);write(Path(r['stage'])/f'{a.action}_failure_{os.environ.get("SLURM_JOB_ID","local")}.json',dict(passed=False,error=repr(e),traceback=traceback.format_exc()));raise


if __name__=='__main__':main()
