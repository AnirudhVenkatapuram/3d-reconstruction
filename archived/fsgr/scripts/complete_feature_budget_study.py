"""Complete low-weight original-feature and nested-image-budget experiments."""
from pathlib import Path
import argparse,copy,importlib.util,json,shlex,shutil,subprocess,sys
import prepare_validation_budget_pilot as base

PYTHON=base.PYTHON;METRIC=base.METRIC_PYTHON
ARMS=dict(native=dict(weighted=False,density=0.,beta=0.,native=True),
    disabled=dict(weighted=False,density=0.,beta=0.,native=False),
    feature_b1e6=dict(weighted=False,density=0.,beta=1e-6,native=False),
    feature_b1e5=dict(weighted=False,density=0.,beta=1e-5,native=False),
    full_b1e6=dict(weighted=True,density=2.,beta=1e-6,native=False),
    full_b1e5=dict(weighted=True,density=2.,beta=1e-5,native=False))
SUBSET_ARMS=['native','disabled','feature_b1e6','full_b1e6']


def checked(stage):
    stage=Path(stage);p=base.read(stage/'PLAN.json');e=base.read(stage/'execution.json')
    if base.sha(stage/'PLAN.json')!=e['plan_sha256']:raise RuntimeError('Plan changed')
    for name,digest in p['source_sha256'].items():
        if base.sha(stage/'source'/name)!=digest:raise RuntimeError('Frozen source changed '+name)
    for case,digest in p['case_sha256'].items():
        if base.sha(Path(case)/'spec.json')!=digest:raise RuntimeError('Case changed')
    return p,e


def launch(stage,phase,gpu=False,array=None,dependency=None):
    stage=Path(stage)
    wall='24:00:00' if phase=='full' else '01:00:00'
    cmd=['sbatch','--parsable','--account=ml_at_uva','--partition='+('gpu' if gpu else 'standard'),
        '--cpus-per-task='+('4' if gpu else '2'),'--mem='+('32G' if gpu else '16G'),'--time='+wall,
        '--job-name=fsgr_feature_budget_'+phase,'--output='+str(stage/(phase+'_%A_%a.out')),'--error='+str(stage/(phase+'_%A_%a.err'))]
    if gpu:cmd+=['--constraint=a6000','--gres=gpu:1']
    if array:cmd+=['--array='+array]
    if dependency:cmd+=['--dependency='+dependency,'--kill-on-invalid-dep=yes']
    cmd+=[str(stage/(phase+'.sh'))]
    r=subprocess.run(cmd,text=True,capture_output=True,check=True)
    return dict(job_id=r.stdout.strip().split(';')[0],command=cmd)


def prepare(repo,stage):
    if stage.exists():raise RuntimeError('Preserve existing feature study')
    stage.mkdir(parents=True);stage=stage.resolve();source=stage/'source'
    shutil.copytree(base.ORIGINAL/'source',source,ignore=shutil.ignore_patterns('__pycache__'))
    base.derived_sources(source)
    for src in [Path(__file__),Path(base.__file__)]:shutil.copyfile(src,source/'scripts'/src.name)
    frozen={str(p.relative_to(source)):base.sha(p) for p in source.rglob('*') if p.is_file()}
    cases={};tasks=[]
    for protocol in ['reconstruction','heldout']:
        parent=base.read(base.ORIGINAL/'cases'/protocol/'spec.json')
        for budget in ([100] if protocol=='reconstruction' else [100,50,25]):
            name=f'{protocol}_{budget}';case=stage/'cases'/name;case.mkdir(parents=True);(case/'source').symlink_to(source,target_is_directory=True)
            if budget==100:pack,cache=Path(parent['pack']),Path(parent['feature_cache_dir'])
            else:pack,cache=base.subset_pack(stage,parent,budget)
            selected=ARMS if budget==100 else {a:ARMS[a] for a in SUBSET_ARMS}
            data=base.read(pack/'transforms.json');train=set(data['train_filenames']);targets=set(data['val_filenames']+data['test_filenames'])
            if protocol=='heldout' and train&targets:raise RuntimeError('Heldout exposure leak')
            if protocol=='reconstruction' and not targets<=train:raise RuntimeError('Recreation exposure changed')
            spec=copy.deepcopy(parent);spec.update(tag=stage.name,pack=str(pack),feature_cache_dir=str(cache),arms=selected,
                source_sha256=frozen,full_steps=30000,canary_steps=601,training_seed=42,validation_only=True,reporting_test_scored=False,
                low_beta_is_new_candidate=True,resource_stop_gaussians=5000000,algorithmic_point_cap=False,
                evaluation_images_intentionally_in_training=protocol=='reconstruction',
                input_sha256={str(pack/'transforms.json'):base.sha(pack/'transforms.json'),
                    str(cache/'provenance.json'):base.sha(cache/'provenance.json'),
                    str(Path(parent['reference_initialization'])):base.sha(parent['reference_initialization'])})
            base.write(case/'spec.json',spec);cases[name]=str(case)
            tasks += [dict(case=name,arm=a,protocol=protocol,budget=budget) for a in selected]
    p=dict(stage=str(stage),cases=cases,tasks=tasks,canary_tasks=tasks,source_sha256=frozen,
        case_sha256={v:base.sha(Path(v)/'spec.json') for v in cases.values()},
        training_seed=42,full_steps=30000,canary_steps=601,account='ml_at_uva',gpu='A6000',
        intended_full_fits=len(tasks),feature_weights=sorted({a['beta'] for a in ARMS.values()}),original_default_beta_point1_retained_as_failed=True,
        scope=('Complementary zero-feature weighted-L1+ADC control at each matched protocol/budget; no new candidate.' if set(ARMS)=={'full_b0'} else 'Fixed discovery block, not multiseed confirmation. Native/disabled/feature/full at canonical100 in both exposure tracks; fixed beta1e-6 feature/full also at heldout50/25.'),
        original_full=dict(saliency_l1_lambda=1.,densification_lambda=2.,feature_objective='matched_gt final-layer activation tokens'),
        reduced_budget_counts={'100':85,'50':43,'25':22},budget_measure='Equal30k updates, report runtime and per-image exposure separately',
        teacher='Frozen single-image context; subset cache safely restricted to actual student training images. No joint-view attention cache reused.',
        reporting_test_scored=False,automatic_method_promotion=False,automatic_sweep_expansion=False,resource_stop=5000000,
        release='Correctness only, not validation score. Every declared case/arm has its own601-step check before its own30k fit.')
    base.write(stage/'PLAN.json',p)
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
    cmd=[PYTHON,str(source/'scripts'/Path(__file__).name),'--stage',str(stage),'--phase']
    for phase in ['canary','full']:(stage/(phase+'.sh')).write_text(shell+shlex.join(cmd+[phase,'--task'])+' "$SLURM_ARRAY_TASK_ID"\n')
    for phase in ['verify','collect']:(stage/(phase+'.sh')).write_text(shell+shlex.join(cmd+[phase])+'\n')
    base.write(stage/'execution.json',dict(status='prepared',jobs={},plan_sha256=base.sha(stage/'PLAN.json')))
    (repo.parents[1]/'local_artifacts/fsgr_research'/stage.name).symlink_to(stage,target_is_directory=True)


def worker(stage,phase,index):
    p,_=checked(stage);task=p['tasks'][index];case=Path(p['cases'][task['case']])
    spec=base.read(case/'spec.json');scripts=Path(stage)/'source/scripts'
    definition=importlib.util.spec_from_file_location('frozen_feature_runner',scripts/'run_validation_budget_components.py')
    runner=importlib.util.module_from_spec(definition);definition.loader.exec_module(runner);runner.ARMS=spec['arms']
    if phase=='full':
        if not (Path(stage)/f'canary_passed_{index}.json').is_file():raise RuntimeError('Missing own correctness gate')
    runner.run(case,task['arm'],canary=phase=='canary')
    if phase=='full':
        subprocess.run([PYTHON,str(scripts/'validate_depth_control.py'),str(case),task['arm']],check=True)
        subprocess.run([METRIC,str(scripts/'paper1_v2_dreamsim.py'),'--evaluation',str(case/task['arm']/'validation')],check=True)


def verify(stage):
    p,e=checked(stage);passed=[];failed=[]
    if 'full' in e['jobs']:raise RuntimeError('Already released')
    for i,t in enumerate(p['tasks']):
        case=Path(p['cases'][t['case']]);output=case/('canary_'+t['arm'])
        try:
            d=base.read(output/'component_audit.json');s=d['statistics'];beta=base.read(case/'spec.json')['arms'][t['arm']]['beta']
            if d['status']!='passed' or d['iterations']!=601 or s['rgb_path_audit']['max_absolute']!=0:raise RuntimeError('Wrong canary status/RGB')
            if not any(x['step']==600 for x in s['refinement_events']):raise RuntimeError('No native refinement')
            if beta and (s['feature_active_steps']!=601 or not s['teacher_frozen'] or not s['teacher_rng_unchanged'] or not s['matched_gt_audit']['exact_training_gt']):raise RuntimeError('Feature target/gradient/freeze audit failed')
            base.write(Path(stage)/f'canary_passed_{i}.json',dict(task=t,audit_sha256=base.sha(output/'component_audit.json'),quality_not_used=True));passed.append(i)
        except Exception as error:failed.append(dict(task=t,error=repr(error)))
    base.write(Path(stage)/'CANARY_DECISION.json',dict(passed=passed,failed=failed,per_cell_correctness_release=True,quality_not_used=True))
    if passed:
        e['jobs']['full']=launch(stage,'full',True,','.join(map(str,passed))+'%4')
        e['jobs']['collect']=launch(stage,'collect',dependency='afterany:'+e['jobs']['full']['job_id'])
    e['status']='correctness_checked_full_released_per_passing_cell';base.write(Path(stage)/'execution.json',e)


def collect(stage):
    p,_=checked(stage);rows=[]
    for task in p['tasks']:
        out=Path(p['cases'][task['case']])/task['arm'];r=dict(task=task,status='incomplete')
        try:
            audit=base.read(out/'component_audit.json');metrics=base.read(out/'validation/metrics_dreamsim.json')
            if audit['iterations']!=30000:raise RuntimeError('Not final30k')
            r.update(status='complete',audit=audit,metrics=metrics)
        except Exception as error:r['error']=repr(error)
        rows.append(r)
    base.write(Path(stage)/'RESULTS.json',dict(rows=rows,reporting_test_scored=False,significance_claim=False,discovery_seed_only=True))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--prepare',action='store_true');parser.add_argument('--submit',action='store_true');parser.add_argument('--zero-combination-control-only',action='store_true');parser.add_argument('--repo',type=Path,default=Path(__file__).resolve().parents[2]);parser.add_argument('--stage',type=Path,required=True);parser.add_argument('--phase',choices=['canary','full','verify','collect']);parser.add_argument('--task',type=int);a=parser.parse_args()
    if a.zero_combination_control_only:
        ARMS={'full_b0':dict(weighted=True,density=2.,beta=0.,native=False)};SUBSET_ARMS=['full_b0']
    if a.prepare:prepare(a.repo,a.stage)
    if a.submit:
        p,e=checked(a.stage)
        if e['jobs']:raise RuntimeError('Already submitted')
        e['jobs']['canary']=launch(a.stage,'canary',True,f'0-{len(p["tasks"])-1}%4')
        e['jobs']['verify']=launch(a.stage,'verify',dependency='afterany:'+e['jobs']['canary']['job_id'])
        e['status']='correctness_canaries_submitted';base.write(a.stage/'execution.json',e);print(json.dumps(e))
    elif a.phase in ['canary','full']:worker(a.stage,a.phase,a.task)
    elif a.phase=='verify':verify(a.stage)
    elif a.phase=='collect':collect(a.stage)
