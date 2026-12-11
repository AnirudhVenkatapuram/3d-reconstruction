"""Isolate native/wrapper/quota/threshold growth from shared native states."""
from pathlib import Path
import argparse,copy,hashlib,importlib.util,json,shlex,shutil,subprocess

PYTHON='/home/qzf7nj/.conda/envs/ns2/bin/python';METRIC='/scratch/qzf7nj/conda/envs/fsgr_dreamsim_recovery/bin/python'
OLD=Path('/scratch/qzf7nj/wriva/fsgr_research/20261029_t02_paired_shift_v2')
PARENTS={'t02':Path('/scratch/qzf7nj/wriva/fsgr_research/20261029_t02_dropout_attribution_v1'),
         't04':Path('/scratch/qzf7nj/wriva/fsgr_research/20261029_t04_dropout_diagnostic_replication_v1')}

def arm(density=0.,native=False,quota=False,uniform=False,map='aligned',mode='error_only'):
    return dict(density=density,native=native,quota=quota,uniform=uniform,map=map,mode=mode,dropout=0.)
ARMS={'native':arm(native=True),'native_repeat':arm(native=True),'disabled':arm(),'disabled_repeat':arm(),
      'quota_uniform':arm(.25,quota=True,uniform=True),
      'quota_error':arm(.25,quota=True),
      'quota_attention':arm(.25,quota=True,mode='attention_only'),
      'quota_shifted':arm(.25,quota=True,map='shifted',mode='attention_only'),
      'threshold_aligned':arm(.25,mode='attention_error'),
      'threshold_shifted':arm(.25,map='shifted',mode='attention_error')}

def read(p):return json.loads(Path(p).read_text())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write(p,d):p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(d,indent=2)+'\n')


def derive_worker(text):
    edits=[
      ('final_step==2200','final_step==p[\'canary_final_step\']'),
      ("knobs=dict(density=0.,dropout=0.,map='aligned',mode='error_only') if prefix", "knobs=dict(density=0.,dropout=0.,map='aligned',mode='error_only',native=True) if prefix"),
      ("cfg=method_configs['splatfacto'];model_config=FsgrModelConfig()", "cfg=method_configs['splatfacto'];plain_config=copy.deepcopy(cfg.pipeline.model);model_config=FsgrModelConfig()"),
      ('cfg.pipeline.model=model_config', "cfg.pipeline.model=plain_config if knobs.get('native') else model_config"),
      ('cache={};growth=[];events=', 'cache={};growth=[];quota_events=[];events='),
      ('value=orig_loss(outputs,batch,metrics_dict)', "value=orig_loss(outputs,batch,metrics_dict)\n            if not holder['active'] and m.step==1001:first['losses']=state_digest(value)"),
      ("if set(first)!= {'rgb','camera','stem'}", "if set(first)!= {'rgb','camera','stem','losses'}"),
      ("m.strategy_state['saliency_count']=None", """m.strategy_state['saliency_count']=None
            if knobs.get('quota'):
                import types
                from fsgr.research.quota_allocation import apply_growth
                def quota_grow(strategy,params,optimizers,state,step):
                    return apply_growth(strategy,params,optimizers,state,step,strength=.25,uniform=knobs.get('uniform',False),events=quota_events)
                m.strategy._grow_gs=types.MethodType(quota_grow,m.strategy)"""),
      ("growth=growth,final_gaussians=", "growth=growth,quota_events=quota_events,actual_model_class=type(m).__module__+'.'+type(m).__name__,knobs=knobs,final_gaussians="),
    ]
    for old,new in edits:
        if text.count(old)!=1:raise RuntimeError('Nonunique paired derivation '+old)
        text=text.replace(old,new)
    compile(text,'run_growth_fork_derived.py','exec')
    return text,edits


def checked(stage):
    p=read(stage/'PLAN.json');e=read(stage/'execution.json');assert sha(stage/'PLAN.json')==e['plan_sha256']
    for name,digest in p['source_sha256'].items():assert sha(stage/'source'/name)==digest
    for name,digest in p['input_sha256'].items():assert sha(name)==digest
    return p,e


def launch(stage,phase,gpu=False,array=None,dependency=None):
    cmd=['sbatch','--parsable','--account=ml_at_uva','--partition='+('gpu' if gpu else 'standard'),'--cpus-per-task='+('4' if gpu else '2'),
         '--mem='+('32G' if gpu else '12G'),'--time='+('02:00:00' if gpu else '00:20:00'),'--job-name=fsgr_growth_'+phase,
         '--output='+str(stage/(phase+'_%A_%a.out')),'--error='+str(stage/(phase+'_%A_%a.err'))]
    if gpu:cmd+=['--constraint=a6000','--gres=gpu:1']
    if array:cmd+=['--array='+array]
    if dependency:cmd+=['--dependency='+dependency,'--kill-on-invalid-dep=yes']
    cmd+=[str(stage/(phase+'.sh'))];r=subprocess.run(cmd,text=True,capture_output=True,check=True)
    return dict(job_id=r.stdout.strip().split(';')[0],command=cmd)


def prepare(repo,stage,capture):
    import numpy as np
    if stage.exists():raise RuntimeError('Preserve growth cohort')
    prior=read(OLD/'PLAN.json')
    for name,digest in prior['source_sha256'].items():assert sha(OLD/'source'/name)==digest
    parent=PARENTS[capture];pp=read(parent/'PLAN.json');spec=read(Path(pp['cases']['42'])/'spec.json')
    stage.mkdir(parents=True);stage=stage.resolve();shutil.copytree(OLD/'source',stage/'source',ignore=shutil.ignore_patterns('__pycache__'))
    derived,edits=derive_worker((OLD/'source/scripts/paired_shift_study.py').read_text())
    (stage/'source/scripts/run_growth_fork_derived.py').write_text(derived)
    shutil.copyfile(repo/'fsgr/fsgr/research/quota_allocation.py',stage/'source/python/fsgr/research/quota_allocation.py')
    shutil.copyfile(__file__,stage/'source/scripts'/Path(__file__).name)
    write(stage/'source/GROWTH_DERIVATION.json',dict(parent=str(OLD),parent_sha256=sha(OLD/'source/scripts/paired_shift_study.py'),replacements=edits,
        model_source_unchanged=True,actual_native_class_arm=True,first_forward_loss_digest_added=True,dropout_off=True))
    manifest=read(parent/'inputs/cache_manifest.json');maps=manifest['map_paths']
    aligned,shifted=Path(maps['attention']),Path(maps['shuffled_attention']);pack=Path(spec['pack']);data=read(pack/'transforms.json')
    names={Path(x).stem for x in data['train_filenames']};assert len(names)==(85 if capture=='t02' else 255)
    assert not set(data['train_filenames'])&set(data['val_filenames']+data['test_filenames'])
    for cache in [aligned,shifted]:
        provenance=read(cache/'provenance.json');assert provenance['train_only'] and set(provenance['input_sha256'])==set(data['train_filenames'])
    guides=stage/'guides';guides.mkdir();pins={str(pack/'transforms.json'):sha(pack/'transforms.json')}
    for name in data['train_filenames']:pins[str(pack/name)]=sha(pack/name)
    for stem in sorted(names):
        with np.load(aligned/(stem+'.npz')) as z:a=z['saliency'].copy()
        with np.load(shifted/(stem+'.npz')) as z:s=z['saliency'].copy()
        assert np.array_equal(np.sort(a.ravel()),np.sort(s.ravel()))
        np.savez_compressed(guides/(stem+'.npz'),aligned=a,shifted=s);pins[str(guides/(stem+'.npz'))]=sha(guides/(stem+'.npz'))
    initializations={}
    for seed in [42,43,44]:
        sp=read(Path(pp['cases'][str(seed)])/'spec.json');target=stage/'inputs'/f'seed{seed}_initialization.json';target.parent.mkdir(exist_ok=True)
        shutil.copyfile(sp['reference_initialization'],target);initializations[str(seed)]=str(target);pins[str(target)]=sha(target)
        cs=stage/'full'/f'seed{seed}'/'spec.json';write(cs,dict(pack=str(pack),reporting_test_scored=False));pins[str(cs)]=sha(cs)
    frozen={str(p.relative_to(stage/'source')):sha(p) for p in (stage/'source').rglob('*') if p.is_file()}
    tasks=[dict(seed=s,arm=a) for s in [42,43,44] for a in ARMS]
    write(stage/'PLAN.json',dict(stage=str(stage),capture=capture,protocol='heldout',pack=str(pack),arms=ARMS,tasks=tasks,initializations=initializations,
        training_stems=sorted(names),source_sha256=frozen,input_sha256=pins,canary_final_step=5000,full_final_step=29999,resource_stop=5000000,
        full_fits=30,actual_native_arm=True,repeat_controls=['native_repeat','disabled_repeat'],source_prefix='Actual native Splatfacto updates0–1000, complete state; fork1001.',
        primary_contrasts=['disabled vs native and both repeats','quota_uniform vs native/disabled/repeats','quota_error/attention/shifted vs quota_uniform','threshold_aligned/shifted vs disabled and quota counterparts'],
        quality_stopping=False,reporting_test_scored=False,automatic_method_promotion=False,
        uniform_hypothesis='Uniform quota is mathematically native current-state candidate selection. A mean gap alone cannot be credited to learned guidance.',
        why_logs='Exact pre-intervention RGB/loss/full-state digests, repeated controls, per-step loss/camera/count, quota selection masks/count audits, prefix ancestry and periodic selected centers/scales.'))
    shell='''#!/bin/bash
set -euo pipefail
module load gcc/11.4.0
module load cuda/12.8.0
export PATH=/home/qzf7nj/.conda/envs/ns2/bin:"${PATH}"
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 MAX_JOBS=4 HF_HUB_OFFLINE=1
export TORCH_CUDA_ARCH_LIST='8.0;8.6'
export TORCH_EXTENSIONS_DIR=/scratch/qzf7nj/wriva/paper1_v2/torch_extensions_cuda128
'''
    shell+='export PYTHONPATH='+shlex.quote(str(stage/'source/python'))+'\n'
    command=[PYTHON,str(stage/'source/scripts'/Path(__file__).name),'--stage',str(stage),'--phase']
    for phase in ['prefix','canary','full']:(stage/(phase+'.sh')).write_text(shell+shlex.join(command+[phase,'--task'])+' "$SLURM_ARRAY_TASK_ID"\n')
    for phase in ['verify','collect']:(stage/(phase+'.sh')).write_text(shell+shlex.join(command+[phase])+'\n')
    write(stage/'execution.json',dict(status='prepared',plan_sha256=sha(stage/'PLAN.json'),jobs={}))
    (repo.parents[1]/'local_artifacts/fsgr_research'/stage.name).symlink_to(stage,target_is_directory=True)


def worker_module(stage):
    spec=importlib.util.spec_from_file_location('frozen_growth_fork',stage/'source/scripts/run_growth_fork_derived.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m


def worker(stage,phase,index):
    p,_=checked(stage);m=worker_module(stage)
    if phase=='prefix':m.worker(stage,[42,43,44][index],'prefix',1000);return
    if phase=='canary':seed=42;name=list(p['arms'])[index];final=5000
    else:task=p['tasks'][index];seed=task['seed'];name=task['arm'];final=29999
    out=m.worker(stage,seed,name,final)
    if phase=='full':
        subprocess.run([PYTHON,str(stage/'source/scripts/validate_depth_control.py'),str(out.parent),name],check=True)
        subprocess.run([METRIC,str(stage/'source/scripts/paper1_v2_dreamsim.py'),'--evaluation',str(out/'validation')],check=True)


def verify(stage):
    p,e=checked(stage)
    if 'full' in e['jobs']:raise RuntimeError('Full already released')
    for name,k in p['arms'].items():
        out=stage/'canary/seed42'/name;a=read(out/'PAIRED_AUDIT.json');probe=read(out/'first_forward_verified.json')
        assert a['final_step']==5000 and a['status']=='passed' and 'losses' in probe['first_forward']
        assert a['actual_model_class'].endswith('.SplatfactoModel' if k['native'] else '.FsgrModel')
        if k['quota']:
            events=a['quota_events'];assert events and max(x['step'] for x in events)>=4000
            assert all(x['matches_native_current_state_counts'] for x in events)
            changed=any(x['step']>=4000 and (x['changed_duplicate'] or x['changed_split']) for x in events)
            assert not changed if k['uniform'] else changed
    write(stage/'CANARIES_PASSED.json',dict(arms=list(p['arms']),actual_native_model_verified=True,common_forward_and_losses_verified=True,quality_not_used=True))
    e['jobs']['full']=launch(stage,'full',True,'0-29%3');e['jobs']['collect']=launch(stage,'collect',dependency='afterany:'+e['jobs']['full']['job_id']);e['status']='all10canaries_passed_30full_forks_released';write(stage/'execution.json',e)


def collect(stage):worker_module(stage).collect(stage)


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--stage',type=Path,required=True);ap.add_argument('--repo',type=Path,default=Path(__file__).resolve().parents[2]);ap.add_argument('--capture',choices=['t02','t04']);ap.add_argument('--prepare',action='store_true');ap.add_argument('--submit',action='store_true');ap.add_argument('--phase',choices=['prefix','canary','full','verify','collect']);ap.add_argument('--task',type=int);a=ap.parse_args()
    if a.prepare:prepare(a.repo,a.stage,a.capture)
    if a.submit:
        p,e=checked(a.stage)
        if e['jobs']:raise RuntimeError('Already submitted')
        e['jobs']['prefix']=launch(a.stage,'prefix',True,'0-2%1');e['jobs']['canary']=launch(a.stage,'canary',True,'0-9%3',dependency='afterok:'+e['jobs']['prefix']['job_id']);e['jobs']['verify']=launch(a.stage,'verify',dependency='afterany:'+e['jobs']['canary']['job_id']);e['status']='prefixes_and10correctness_canaries_submitted';write(a.stage/'execution.json',e);print(json.dumps(e))
    elif a.phase in ['prefix','canary','full']:worker(a.stage,a.phase,a.task)
    elif a.phase=='verify':verify(a.stage)
    elif a.phase=='collect':collect(a.stage)
