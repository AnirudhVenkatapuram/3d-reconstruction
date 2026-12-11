#!/usr/bin/env python3
"""Durable A100-80 recovery/guard; preserve primary failed calibration artifacts."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path('/scratch/qzf7nj/wriva/paper1_v2')
RECEIPT = Path(__file__).resolve().parents[2] / 'papers/paper1/calibration_submissions_v2.json'


def primary_job(index):
    receipt = json.loads(RECEIPT.read_text())
    for array in receipt['vggt_arrays']:
        if index in array['tasks']:
            return str(array['job_id'])
    raise ValueError(f'No current primary VGGT array for task {index}')


def paths(index):
    scene, budget = ['t02','t04'][index//3], [100,90,75][index%3]
    parent = ROOT / 'calibration' / scene / str(budget)
    return scene, budget, parent/'vggt', parent/'vggt_a10080_retry'


def reason(index):
    _, _, primary, _ = paths(index)
    if (primary/'calibration_complete.json').exists(): return False, 'primary complete'
    failure = primary/'calibration_failed.json'
    txt = failure.read_text().lower() if failure.exists() else ''
    accounting = subprocess.run(['sacct','-j',f'{primary_job(index)}_{index}','--format=State','--noheader','-P'],capture_output=True,text=True).stdout
    retry = any(word in txt for word in ('out of memory','outofmemory','memoryerror')) or any(word in accounting for word in ('OUT_OF_MEMORY','TIMEOUT','NODE_FAIL'))
    return retry, ('memory/time/node failure' if retry else 'non-retriable primary failure: '+accounting.strip())


def registry():
    result = {}
    for i in range(6):
        scene,budget,primary,retry=paths(i)
        selected = primary if (primary/'calibration_complete.json').exists() else retry if (retry/'calibration_complete.json').exists() else None
        result[f'{scene}/{budget}/vggt'] = dict(selected_calibration=str(selected) if selected else None,
            primary=str(primary), recovery=str(retry), primary_complete=(primary/'calibration_complete.json').exists(),
            recovery_complete=(retry/'calibration_complete.json').exists())
    p=ROOT/'calibration_selected_paths.json';tmp=p.with_suffix(f'.{os.getpid()}.tmp');tmp.write_text(json.dumps(result,indent=2)+'\n');tmp.replace(p)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--guard-job-id')
    ap.add_argument('--task',type=int)
    a=ap.parse_args()
    if a.guard_job_id:
        reports=[]
        for i in range(6):
            retry,why=reason(i)
            if not retry: subprocess.run(['scancel',f'{a.guard_job_id}_{i}'],check=False)
            accounting=subprocess.run(['sacct','-j',f'{primary_job(i)}_{i}',
                '--format=JobID,State,ExitCode,NodeList,AllocTRES','-P'],capture_output=True,text=True).stdout
            reports.append(dict(task=i,retry=retry,reason=why,primary_allocated_resources=accounting))
        (ROOT/'logs'/'vggt_recovery_guard.json').write_text(json.dumps(reports,indent=2)+'\n')
        registry();print(json.dumps(reports,indent=2));return
    i=a.task if a.task is not None else int(os.environ['SLURM_ARRAY_TASK_ID'])
    scene,budget,primary,out=paths(i)
    retry,why=reason(i)
    if not retry:
        print('No A100-80 retry:',why);registry();return
    import torch
    environment=dict(task=i, reason=why, output=str(out), torch_version=torch.__version__,
        cuda=torch.version.cuda, gpu=torch.cuda.get_device_name() if torch.cuda.is_available() else None,
        gpu_total_memory_bytes=torch.cuda.get_device_properties(0).total_memory if torch.cuda.is_available() else None,
        slurm_job_id=os.environ.get('SLURM_JOB_ID'), slurm_array_job_id=os.environ.get('SLURM_ARRAY_JOB_ID'))
    (ROOT/'logs'/f"vggt_recovery_{os.environ.get('SLURM_JOB_ID','local')}_{i}_environment.json").write_text(json.dumps(environment,indent=2)+'\n')
    cmd=[sys.executable,'wriva_work/scripts/paper1_v2_calibrate.py','--pack',str(ROOT/'splits'/scene/'reconstruction'/str(budget)),
         '--heldout-pack',str(ROOT/'splits'/scene/'heldout'/str(budget)), '--pose-source','vggt','--output',str(out),'--threads','8']
    run=subprocess.run(cmd)
    if run.returncode==0:
        (primary/'recovery_pointer.json').write_text(json.dumps(dict(selected_output=str(out),reason=why),indent=2)+'\n')
    registry()
    raise SystemExit(run.returncode)


if __name__=='__main__': main()
