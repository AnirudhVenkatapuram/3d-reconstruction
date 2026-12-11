#!/usr/bin/env python3
"""Submit the immutable 90-cell Ninja recovery through smoke and canary gates."""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import shlex
import shutil
import subprocess
from paper1_v2_batch_env import DEFAULT_PYTHON,batch_environment

HERE=Path(__file__).resolve().parent
REPO=HERE.parents[1]

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write(p,d):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_suffix(p.suffix+'.tmp')
    tmp.write_text(json.dumps(d,indent=2)+'\n');tmp.replace(p)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--manifest',type=Path,default=REPO/'papers/paper1/experiment_manifest_v2_splat_recovery_20261027.json')
    p.add_argument('--submit',action='store_true')
    args=p.parse_args();manifest=json.loads(args.manifest.read_text());stage=Path(manifest['recovery']['stage'])
    cells=manifest['cells'];assert len(cells)==90 and all(c['renderer']=='splatfacto' and c['iterations']==30000 for c in cells)
    assert all(Path(c['prior_attempt_output'])!=Path(c['output']) for c in cells)
    receipt_path=stage/'execution.json'
    if receipt_path.exists():raise SystemExit('Existing recovery execution receipt: refusing duplicate submission')
    source=stage/'source';source.mkdir(exist_ok=False)
    names=['paper1_v2_recover_splatfacto.py','paper1_v2_batch_env.py','paper1_v2_submit_splat_recovery.py']
    for name in names:shutil.copy2(HERE/name,source/name)
    canaries=[next(i for i,c in enumerate(cells) if c['cell_id']==name) for name in
             ['t02_100_reconstruction_wriva_splatfacto_seed42','t04_100_heldout_vggt_splatfacto_seed43']]
    remaining=[i for i in range(len(cells)) if i not in canaries];assert len(remaining)==88
    receipt=dict(schema_version=2,account='ml_at_uva',stage=str(stage),manifest=str(args.manifest.resolve()),
                 manifest_sha256=sha(args.manifest),launcher_source=dict(path=str(source),sha256={n:sha(source/n) for n in names}),
                 groups=dict(canaries=canaries,remaining=remaining),smoke_cell_index=canaries[0],smoke_iterations=700,
                 smoke_output=str(stage/'smoke_700'),smoke_verified=str(stage/'smoke_verified.json'),
                 canaries_verified=str(stage/'canaries_verified.json'),jobs={},status='prepared; no scientific runtime changes')
    public=REPO/'papers/paper1/splat_recovery_submissions_20261027.json'
    def save():write(receipt_path,receipt);write(public,receipt)
    save();scripts=stage/'scripts';scripts.mkdir();logs=stage/'logs';logs.mkdir()
    actions=[('smoke','smoke',None),('verify_smoke','verify_smoke',None),('canaries','worker','canaries'),
             ('verify_canaries','verify_canaries',None),('remaining','worker','remaining'),
             ('guard_smoke','guard_smoke',None),('guard_canaries','guard_canaries',None)]
    for name,action,group in actions:
        command=[DEFAULT_PYTHON,str(source/'paper1_v2_recover_splatfacto.py'),'--receipt',str(receipt_path),'--action',action]
        if group:command+=['--group',group]
        path=scripts/f'{name}.slurm';path.write_text('#!/bin/bash\n'+batch_environment(DEFAULT_PYTHON)+shlex.join(command)+'\n')
    receipt['batch_scripts_sha256']={name:sha(scripts/f'{name}.slurm') for name,_,_ in actions};save()
    if not args.submit:print(json.dumps(receipt,indent=2));return
    def submit(name,dep=None,gpu=False,array=None):
        cmd=['sbatch','--parsable','--account','ml_at_uva','--partition','gpu,interactive' if gpu else 'standard,interactive',
             '--cpus-per-task','4' if gpu else '2','--mem','32G' if gpu else '16G',
             '--time','00:20:00' if name=='smoke' else ('04:00:00' if gpu else '00:10:00'),
             '--job-name',f'p1_splatfix_{name}','--output',str(logs/f'{name}_%A_%a.out'),'--error',str(logs/f'{name}_%A_%a.err')]
        if gpu:cmd+=['--gres','gpu:1','--constraint','a6000|a40|a100|rtx_3090']
        if dep:cmd+=['--dependency',dep,'--kill-on-invalid-dep=yes']
        if array:cmd+=['--array',array]
        cmd+=[str(scripts/f'{name}.slurm')]
        job=subprocess.check_output(cmd,text=True).strip().split(';')[0]
        receipt['jobs'][name]=dict(job_id=job,dependency=dep,command=cmd,gpu=gpu,array=array);save()
        if gpu:subprocess.run(['scontrol','update',f'JobId={job}','Partition=gpu,interactive','Features=a6000|a40|a100|rtx_3090'],check=True)
        return job
    smoke=submit('smoke',gpu=True)
    smoke_verify=submit('verify_smoke',dep=f'afterany:{smoke}')
    canary=submit('canaries',dep=f'afterok:{smoke_verify}',gpu=True,array='0-1%2')
    canary_verify=submit('verify_canaries',dep=f'afterany:{canary}')
    submit('remaining',dep=f'afterok:{canary_verify}',gpu=True,array='0-87%6')
    submit('guard_smoke',dep=f'afterany:{smoke_verify}')
    submit('guard_canaries',dep=f'afterany:{canary_verify}')
    receipt['status']='queued: 700-step exact-batch smoke, two 30000-step canaries, then 88 remaining cells; every stage verifies before further training'
    save();print(json.dumps(dict(receipt=str(receipt_path),manifest=str(args.manifest),jobs=receipt['jobs']),indent=2))

if __name__=='__main__':main()
