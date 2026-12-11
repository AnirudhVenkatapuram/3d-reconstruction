"""Read-only Paper1 VGGT-pose Splatfacto evaluation on Paper2 validation views."""
from pathlib import Path
import argparse,hashlib,json,shlex,shutil,subprocess

PYTHON='/home/qzf7nj/.conda/envs/ns2/bin/python'
METRIC='/scratch/qzf7nj/conda/envs/fsgr_dreamsim_recovery/bin/python'
MANIFEST=Path('/scratch/qzf7nj/wriva/paper1_v2/hardware/20261028_a6000_harmonization_v1/effective_manifest.json')
SOURCE=Path('/scratch/qzf7nj/wriva/fsgr_research/20261029_t02_feature_budget_completion_v1/source')
def read(p):return json.loads(Path(p).read_text())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write(p,d):Path(p).parent.mkdir(parents=True,exist_ok=True);Path(p).write_text(json.dumps(d,indent=2)+'\n')


def prepare(repo,stage):
    if stage.exists():raise RuntimeError('Preserve reference evaluation')
    stage.mkdir(parents=True);stage=stage.resolve();shutil.copytree(SOURCE,stage/'source',ignore=shutil.ignore_patterns('__pycache__'))
    shutil.copyfile(__file__,stage/'source/scripts'/Path(__file__).name)
    m=read(MANIFEST);cells=[c for c in m['cells'] if c['renderer']=='splatfacto' and c['pose_source']=='vggt' and c['budget']==100]
    assert len(cells)==12;tasks=[];pins={str(MANIFEST):sha(MANIFEST)}
    for c in cells:
        original=Path(c['output']);complete=read(original/'training_complete.json');cfg=Path(complete['config']);checkpoints=list((cfg.parent/'nerfstudio_models').glob('step-000029999.ckpt'))
        if len(checkpoints)!=1:raise RuntimeError('Missing final native checkpoint')
        pack=Path(c['pack']);reference=read(Path(c['reference_pack'])/'transforms.json');data=read(pack/'transforms.json')
        assert data['val_filenames']==reference['val_filenames'] and data['test_filenames']==reference['test_filenames']
        observed=c['track']=='reconstruction';targets=set(data['val_filenames']+data['test_filenames'])
        assert (targets<=set(data['train_filenames'])) if observed else not targets&set(data['train_filenames'])
        for name in data['val_filenames']:
            assert sha(pack/name)==sha(Path(c['reference_pack'])/name)
            pins[str(pack/name)]=sha(pack/name)
        pins.update({str(cfg):sha(cfg),str(checkpoints[0]):sha(checkpoints[0]),str(pack/'transforms.json'):sha(pack/'transforms.json')})
        case=stage/'cases'/c['cell_id'];out=case/'vggt_native';out.mkdir(parents=True)
        write(case/'spec.json',dict(pack=str(pack),protocol=c['track'],capture=c['scene'],training_seed=c['seed'],reporting_test_scored=False))
        shutil.copyfile(original/'training_complete.json',out/'training_complete.json')
        tasks.append(dict(case=str(case),arm='vggt_native',capture=c['scene'],protocol=c['track'],seed=c['seed'],source=str(original)))
    frozen={str(p.relative_to(stage/'source')):sha(p) for p in (stage/'source').rglob('*') if p.is_file()}
    write(stage/'PLAN.json',dict(stage=str(stage),tasks=tasks,source_sha256=frozen,input_sha256=pins,reporting_test_scored=False,
        renderer='Native Nerfstudio Splatfacto; not a separate original-3DGS implementation',
        calibration_exposure=m['calibration_protocol'],scope='Whole-pipeline comparison with different camera sources. VGGT pose estimation is target-assisted; renderer heldout images remain excluded from fitting.',
        metric_views='Exactly Paper2 canonical validation identities, never Paper1 test means'))
    shell='''#!/bin/bash
set -euo pipefail
module load gcc/11.4.0
module load cuda/12.8.0
export PATH=/home/qzf7nj/.conda/envs/ns2/bin:"${PATH}"
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 HF_HUB_OFFLINE=1
export TORCH_EXTENSIONS_DIR=/scratch/qzf7nj/wriva/paper1_v2/torch_extensions_cuda128
export TORCH_CUDA_ARCH_LIST='8.0;8.6'
'''
    shell+='export PYTHONPATH='+shlex.quote(str(stage/'source/python'))+'\n'
    cmd=[PYTHON,str(stage/'source/scripts'/Path(__file__).name),'--stage',str(stage)]
    (stage/'evaluate.sh').write_text(shell+shlex.join(cmd+['--task'])+' "$SLURM_ARRAY_TASK_ID"\n')
    (stage/'collect.sh').write_text(shell+shlex.join(cmd+['--collect'])+'\n')
    write(stage/'execution.json',dict(plan_sha256=sha(stage/'PLAN.json'),status='prepared',jobs={}))
    (repo.parents[1]/'local_artifacts/fsgr_research'/stage.name).symlink_to(stage,target_is_directory=True)


def checked(stage):
    p=read(stage/'PLAN.json');e=read(stage/'execution.json');assert sha(stage/'PLAN.json')==e['plan_sha256']
    for name,digest in p['source_sha256'].items():assert sha(stage/'source'/name)==digest
    for name,digest in p['input_sha256'].items():assert sha(name)==digest
    return p,e


def worker(stage,index):
    p,_=checked(stage);t=p['tasks'][index];scripts=stage/'source/scripts'
    subprocess.run([PYTHON,str(scripts/'validate_depth_control.py'),t['case'],t['arm']],check=True)
    subprocess.run([METRIC,str(scripts/'paper1_v2_dreamsim.py'),'--evaluation',str(Path(t['case'])/t['arm']/'validation')],check=True)


def submit(stage):
    p,e=checked(stage)
    if e['jobs']:raise RuntimeError('Already submitted')
    cmd=['sbatch','--parsable','--account=ml_at_uva','--partition=gpu','--constraint=a6000','--gres=gpu:1','--cpus-per-task=4','--mem=24G','--time=01:00:00','--array=0-11%3','--job-name=fsgr_vggt_validation_reference',f'--output={stage}/evaluate_%A_%a.out',f'--error={stage}/evaluate_%A_%a.err',str(stage/'evaluate.sh')]
    r=subprocess.run(cmd,text=True,capture_output=True,check=True);job=r.stdout.strip().split(';')[0];e['jobs']['evaluate']=dict(job_id=job,command=cmd)
    cmd=['sbatch','--parsable','--account=ml_at_uva','--partition=standard','--cpus-per-task=2','--mem=8G','--time=00:10:00','--job-name=fsgr_vggt_reference_collect','--dependency=afterany:'+job,'--kill-on-invalid-dep=yes',f'--output={stage}/collect_%j.out',f'--error={stage}/collect_%j.err',str(stage/'collect.sh')]
    r=subprocess.run(cmd,text=True,capture_output=True,check=True);e['jobs']['collect']=dict(job_id=r.stdout.strip().split(';')[0],command=cmd);e['status']='12read_only_evaluations_submitted';write(stage/'execution.json',e);print(json.dumps(e))


def collect(stage):
    p,_=checked(stage);rows=[]
    for t in p['tasks']:
        r=dict(task=t,status='incomplete')
        try:
            m=read(Path(t['case'])/t['arm']/'validation/metrics_dreamsim.json');assert m['step']==29999 and m['reporting_test_scored'] is False
            r.update(status='complete',metrics=m)
        except Exception as error:r['error']=repr(error)
        rows.append(r)
    write(stage/'RESULTS.json',dict(rows=rows,completed=sum(r['status']=='complete' for r in rows),expected=12,reporting_test_scored=False,calibration_exposure=p['calibration_exposure']))


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--stage',type=Path,required=True);ap.add_argument('--repo',type=Path,default=Path(__file__).resolve().parents[2]);ap.add_argument('--prepare',action='store_true');ap.add_argument('--submit',action='store_true');ap.add_argument('--task',type=int);ap.add_argument('--collect',action='store_true');a=ap.parse_args()
    if a.prepare:prepare(a.repo,a.stage)
    if a.submit:submit(a.stage)
    elif a.task is not None:worker(a.stage,a.task)
    elif a.collect:collect(a.stage)
