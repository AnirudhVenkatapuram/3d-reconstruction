"""R2 bounded topology-history mediation pilot; uses frozen AUTH94 native forks."""
from pathlib import Path
import argparse,copy,hashlib,importlib.util,json,os,shlex,shutil,subprocess,sys,tempfile,traceback

PYTHON='/home/qzf7nj/.conda/envs/ns2/bin/python'
ROOT=Path('/sfs/gpfs/tardis/home/qzf7nj/nerf/local_artifacts/fsgr_research')
DEFAULT=ROOT/'20261105_reliable_allocation_v1/r2'
NAMES=['record','adaptive_repeat','replay','replay_repeat']

def read(p):return json.loads(Path(p).read_text())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write(p,d):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.NamedTemporaryFile(mode='w',dir=p.parent,delete=False) as stream:
        stream.write(json.dumps(d,indent=2)+'\n');temporary=stream.name
    os.replace(temporary,p)

def checked(stage):
    p=read(stage/'PLAN.json');e=read(stage/'execution.json')
    assert sha(stage/'PLAN.json')==e['plan_sha256']
    for name,digest in p['source_sha256'].items():assert sha(stage/'source'/name)==digest
    for name,digest in p['input_sha256'].items():assert sha(name)==digest
    return p,e

def prepare(base,repo):
    if base.exists():raise RuntimeError('Preserve existing R2 pilot')
    r1=read(base.parent/'r1/RESULTS.json');assert r1['decision']['R1']=='PASS_TO_R2'
    assert read(base.parent/'r1/STATE_SOURCE_AUDIT.json')['checked_forks']==60
    base.mkdir(parents=True)
    for capture in ['t02','t04']:
        parent=ROOT/f'20261101_{capture}_paired_growth_attribution_v1';old=read(parent/'PLAN.json')
        for name,digest in old['source_sha256'].items():assert sha(parent/'source'/name)==digest
        stage=base/capture;stage.mkdir();stage=stage.resolve();source=stage/'source'
        shutil.copytree(parent/'source',source,ignore=shutil.ignore_patterns('__pycache__'))
        worker=source/'scripts/run_growth_fork_derived.py';text=worker.read_text()
        assert text.count('config.steps_per_save=1000')==1
        worker.write_text(text.replace('config.steps_per_save=1000','config.steps_per_save=1000000'))
        shutil.copyfile(__file__,source/'scripts/topology_replay_pilot.py')
        shutil.copyfile(repo/'fsgr/fsgr/research/topology_replay.py',source/'python/fsgr/research/topology_replay.py')
        write(source/'TOPOLOGY_DERIVATION.json',dict(parent=str(parent),changes=['checkpoint cadence only; final checkpoint retained','native strategy operations recorded/replayed after first state verification'],model_and_optimizer_implementation_changed=False))
        (stage/'prefixes').symlink_to((parent/'prefixes').resolve(),target_is_directory=True)
        p=copy.deepcopy(old);p.update(stage=str(stage),tasks=[dict(seed=s,arm=a) for s in [42,43] for a in NAMES],
            arms={name:dict(density=0.,native=True,quota=False,uniform=False,map='aligned',mode='error_only',dropout=0.) for name in NAMES},
            canary_final_step=-1,full_final_step=5000,full_fits=8,
            objective='Topology-history mediation; no novel-method or heldout-quality claim',
            source_sha256={str(f.relative_to(source)):sha(f) for f in source.rglob('*') if f.is_file()},
            source_prefix='Reuse immutable AUTH94 actual-native step1000 states; all arms plain SplatfactoModel',
            scientific_threshold=dict(rms_loss_reduction=.5,required_cases=3,total_cases=4,window=[2001,5000]),
            max_scientific_forks=16,max_gpu_wall_hours=10,quality_stopping=False,reporting_test_scored=False)
        for seed in [42,43]:
            spec=stage/'full'/f'seed{seed}'/'spec.json';write(spec,dict(pack=p['pack'],reporting_test_scored=False));p['input_sha256'][str(spec)]=sha(spec)
            meta=read(stage/'prefixes'/f'seed{seed}'/'paired_prefix.json')
            p['input_sha256'][str(stage/'prefixes'/f'seed{seed}'/'sidecar.pt')]=meta['sidecar_sha256']
            p['input_sha256'][meta['checkpoint']]=meta['checkpoint_sha256']
        write(stage/'PLAN.json',p);write(stage/'execution.json',dict(plan_sha256=sha(stage/'PLAN.json'),status='prepared',jobs={}))
        shell='''#!/bin/bash
set -euo pipefail
module load gcc/11.4.0
module load cuda/12.8.0
export PATH=/home/qzf7nj/.conda/envs/ns2/bin:"${PATH}"
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 MAX_JOBS=4 HF_HUB_OFFLINE=1
export TORCH_CUDA_ARCH_LIST='8.0;8.6'
export TORCH_EXTENSIONS_DIR=/scratch/qzf7nj/wriva/paper1_v2/torch_extensions_cuda128
'''
        shell+='export PYTHONPATH='+shlex.quote(str(source/'python'))+'\n'
        command=[PYTHON,str(source/'scripts/topology_replay_pilot.py'),'--base',str(base.resolve()),'--stage',str(stage),'--phase']
        (stage/'worker.sh').write_text(shell+shlex.join(command+['worker','--task'])+' "$SLURM_ARRAY_TASK_ID"\n')
        for phase in ['gate','collect']:(stage/(phase+'.sh')).write_text(shell+shlex.join(command+[phase])+'\n')
    write(base/'DECLARATION.json',dict(captures=['t02','t04'],seeds=[42,43],arms=NAMES,scientific_forks=16,
        steps=[1001,5000],feature_loss=False,teacher=False,reporting_test_scored=False,
        total_gpu_wall_hours_cap=10,concurrency=2,gate='50percent RMS loss-disagreement reduction in3of4 valid cases',
        child_plan_sha256={cap:sha(base/cap/'PLAN.json') for cap in ['t02','t04']}))

def launch(stage,phase,gpu=False,array=None,dependency=None):
    cmd=['sbatch','--parsable','--account=ml_at_uva','--partition='+('gpu' if gpu else 'standard'),
        '--cpus-per-task='+('4' if gpu else '2'),'--mem='+('32G' if gpu else '12G'),
        '--time='+('00:30:00' if gpu else '00:20:00'),'--job-name=allocation_replay_'+phase,
        '--output='+str(stage/(phase+'_%A_%a.out')),'--error='+str(stage/(phase+'_%A_%a.err'))]
    if gpu:cmd+=['--constraint=a6000','--gres=gpu:1']
    if array:cmd+=['--array='+array]
    if dependency:cmd+=['--dependency='+dependency,'--kill-on-invalid-dep=yes']
    cmd+=[str(stage/('worker.sh' if gpu else phase+'.sh'))]
    r=subprocess.run(cmd,text=True,capture_output=True,check=True)
    return dict(job_id=r.stdout.strip().split(';')[0],command=cmd)

def submit(base):
    for capture in ['t02','t04']:
        stage=(base/capture).resolve();p,e=checked(stage)
        if e['jobs']:raise RuntimeError('Already submitted')
        e['jobs']['records']=launch(stage,'records',True,'0,4%1')
        e['jobs']['replay_check']=launch(stage,'replay_check',True,'2',dependency='afterok:'+e['jobs']['records']['job_id'])
        e['jobs']['gate']=launch(stage,'gate',dependency='afterany:'+e['jobs']['replay_check']['job_id'])
        e['status']='records_and_first_replay_submitted_remaining_forks_correctness_gated';write(stage/'execution.json',e)
        print(capture,{k:v['job_id'] for k,v in e['jobs'].items()})

def worker(stage,index):
    p,_=checked(stage);t=p['tasks'][index];seed,name=t['seed'],t['arm'];out=stage/'full'/f'seed{seed}'/name
    reference=out.parent/'record/tape' if name.startswith('replay') else None
    if reference:
        a=read(out.parent/'record/TOPOLOGY_AUDIT.json');assert a['status']=='passed' and sha(reference/'manifest.json')==a['tape_sha256']
    import torch
    from nerfstudio.engine.trainer import Trainer
    from fsgr.research.topology_replay import install_topology_tape
    original=Trainer.train_iteration;holder={}
    def iteration(self,step):
        if not holder:
            assert step==1001 and (out/'first_forward_verified.json').exists()
            model=self.pipeline.model
            assert type(model).__name__=='SplatfactoModel' and type(model.strategy).__name__=='DefaultStrategy'
            holder['tape']=install_topology_tape(model,out/'tape',reference)
        return original(self,step)
    Trainer.train_iteration=iteration
    spec=importlib.util.spec_from_file_location('frozen_replay_native_worker',stage/'source/scripts/run_growth_fork_derived.py')
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    try:
        result=module.worker(stage,seed,name,5000);assert result==out
        audit=holder['tape'].finish();native=read(out/'PAIRED_AUDIT.json')
        assert native['final_step']==5000 and native['actual_model_class'].endswith('.SplatfactoModel') and native['full_state_verified']
        write(out/'TOPOLOGY_AUDIT.json',dict(status='passed',seed=seed,arm=name,mode=audit['mode'],
            phases=len(audit['phases']),operations=audit['total_operations'],final_step=5000,
            tape_sha256=sha(out/'tape/manifest.json'),reference_sha256=audit['reference_sha256'],
            exact_event_count_rng_checks=True,reporting_test_scored=False,quality_evaluation_performed=False))
    except BaseException as error:
        write(stage/f'TOPOLOGY_FAILURE_{index}.json',dict(task=t,error=repr(error),traceback=traceback.format_exc(),automatic_retry=False));raise

def verify_replay(stage,seed):
    import numpy as np
    parent=stage/'full'/f'seed{seed}';a=read(parent/'record/TOPOLOGY_AUDIT.json')
    c=read(parent/'replay/TOPOLOGY_AUDIT.json');assert a['status']==c['status']=='passed'
    assert c['reference_sha256']==a['tape_sha256'] and a['operations']==c['operations'] and a['phases']==c['phases']
    aa=[json.loads(x) for x in (parent/'record/training_trace.jsonl').read_text().splitlines()]
    cc=[json.loads(x) for x in (parent/'replay/training_trace.jsonl').read_text().splitlines()]
    assert len(aa)==len(cc)==4000
    assert all((x['step'],x['stem'],x['count'])==(y['step'],y['stem'],y['count']) for x,y in zip(aa,cc))
    with np.load(parent/'record/final_prefix_ancestry.npz') as x,np.load(parent/'replay/final_prefix_ancestry.npz') as y:
        assert np.array_equal(x['prefix_ancestor'],y['prefix_ancestor'])
    return dict(seed=seed,events_counts_rng_cameras_ancestry_match=True,quality_not_used=True)

def gate(stage):
    p,e=checked(stage)
    if 'remaining' in e['jobs']:raise RuntimeError('Remaining forks already released')
    proof=verify_replay(stage,42);write(stage/'CORRECTNESS_PASSED.json',proof)
    e['jobs']['remaining']=launch(stage,'remaining',True,'1,3,5,6,7%1')
    e['jobs']['collect']=launch(stage,'collect',dependency='afterany:'+e['jobs']['remaining']['job_id'])
    e['status']='first_replay_passed_remaining5forks_released';write(stage/'execution.json',e)

def collect(base,stage):
    import numpy as np
    p,_=checked(stage);cases=[]
    for seed in [42,43]:
        parent=stage/'full'/f'seed{seed}';status='complete';error=None;traces={}
        try:
            verify_replay(stage,seed)
            for name in NAMES:
                a=read(parent/name/'TOPOLOGY_AUDIT.json');assert a['status']=='passed'
                traces[name]=[json.loads(x) for x in (parent/name/'training_trace.jsonl').read_text().splitlines()]
            aa=traces['record'];assert all(len(t)==4000 and all((a['step'],a['stem'])==(b['step'],b['stem']) for a,b in zip(aa,t)) for t in traces.values())
            assert all(a['count']==b['count'] for a,b in zip(traces['replay'],traces['replay_repeat']))
            rms={}
            for x,y,label in [('record','adaptive_repeat','adaptive'),('replay','replay_repeat','replay')]:
                delta=[a['loss']-b['loss'] for a,b in zip(traces[x],traces[y]) if 2001<=a['step']<=5000]
                assert len(delta)==3000;rms[label]=float(np.sqrt(np.mean(np.array(delta)**2)))
            ratio=rms['replay']/rms['adaptive'] if rms['adaptive']>0 else None
        except Exception as exc:status='incomplete_or_invalid';error=repr(exc);rms={};ratio=None
        cases.append(dict(capture=p['capture'],seed=seed,status=status,error=error,rms=rms,ratio=ratio,
            meets_screen=ratio is not None and ratio<=.5))
    write(stage/'RESULTS.json',dict(cases=cases,threshold=.5,reporting_test_scored=False,method_claim=False))
    # Each collector only writes its own case file. The last one also writes the joint gate.
    others=[base/c/'RESULTS.json' for c in ['t02','t04']]
    if all(f.exists() for f in others):
        allcases=[x for f in others for x in read(f)['cases']];assert len(allcases)==4
        valid=all(x['status']=='complete' for x in allcases);passed=valid and sum(x['meets_screen'] for x in allcases)>=3
        write(base/'RESULTS.json',dict(cases=allcases,valid=valid,decision='PASS_TO_R3_DESIGN' if passed else 'NO_GO' if valid else 'INCOMPLETE_INFRASTRUCTURE',
            new_method_established=False,quality_claim=False,automatic_further_training=False))
        lines=['# R2 topology-replay causal pilot','','| Capture | Seed | Status | Adaptive RMS | Replay RMS | Ratio |','|---|---:|---|---:|---:|---:|']
        for c in allcases:lines.append(f'| {c["capture"]} | {c["seed"]} | {c["status"]} | {c["rms"].get("adaptive")} | {c["rms"].get("replay")} | {c["ratio"]} |')
        lines+=['',f'Decision: {"PASS_TO_R3_DESIGN" if passed else "NO_GO" if valid else "INCOMPLETE_INFRASTRUCTURE"}. No automatic method-pilot training.']
        (base/'RESULTS.md').write_text('\n'.join(lines)+'\n')

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--base',type=Path,default=DEFAULT);ap.add_argument('--stage',type=Path);ap.add_argument('--repo',type=Path,default=Path(__file__).resolve().parents[2]);ap.add_argument('--prepare',action='store_true');ap.add_argument('--submit',action='store_true');ap.add_argument('--phase',choices=['worker','gate','collect']);ap.add_argument('--task',type=int);a=ap.parse_args()
    if a.prepare:prepare(a.base,a.repo)
    if a.submit:submit(a.base)
    if a.phase=='worker':worker(a.stage,a.task)
    elif a.phase=='gate':gate(a.stage)
    elif a.phase=='collect':collect(a.base,a.stage)
