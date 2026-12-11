"""Missing original-component pairs and locked feature-win seed replications."""
from pathlib import Path
import argparse,copy,hashlib,json,shlex,shutil
import complete_feature_budget_study as engine

PARENT=Path('/scratch/qzf7nj/wriva/fsgr_research/20261029_t02_feature_budget_completion_v1')
MANIFEST=Path('/scratch/qzf7nj/wriva/paper1_v2/hardware/20261028_a6000_harmonization_v1/effective_manifest.json')

def read(p):return json.loads(Path(p).read_text())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write(p,d):p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(d,indent=2)+'\n')
def knobs(weighted=False,density=0.,beta=0.,native=False):return dict(weighted=weighted,density=density,beta=beta,native=native,saliency_l1_lambda=1.)

PAIRS={'l1_only':knobs(True),'l1_only_repeat':knobs(True),
       'density_only':knobs(density=2.),'density_only_repeat':knobs(density=2.),
       'l1_feature':knobs(True,beta=1e-5),'density_feature':knobs(density=2.,beta=1e-5)}
REPLICATION={'native':knobs(native=True),'native_repeat':knobs(native=True),
             'disabled':knobs(),'disabled_repeat':knobs(),'feature_b1e5':knobs(beta=1e-5)}


def derive_runner(text,graph_zero=False):
    old='"--seed", "42", "--iterations"'
    if text.count(old)!=1 or text.count('arm != "disabled"')!=3:raise RuntimeError('Unexpected parent worker')
    text=text.replace(old,'"--seed", str(spec["training_seed"]), "--iterations"').replace('arm != "disabled"','not arm.startswith("disabled")').replace('native seed42','declared native seed')
    if graph_zero:
        old='''            return value

        model.get_loss_dict = losses'''
        new='''            if knobs.get("feature_graph_zero"):
                # Preserve live teacher, matched target and custom photometric
                # path; remove only the feature gradient after raw audits.
                value["perceptual_vggt"] = value["perceptual_vggt"] * 0.
                stats["zero_feature_gradient_steps"] = stats.get("zero_feature_gradient_steps", 0) + 1
                if stats["zero_feature_gradient_steps"] == 1:
                    zero = torch.autograd.grad(value["perceptual_vggt"], outputs["rgb"], retain_graph=True)[0]
                    if torch.count_nonzero(zero):
                        raise RuntimeError("Zero-feature graph control has nonzero RGB gradient")
                    stats["actual_feature_rgb_gradient_norm_after_zero"] = float(zero.norm())
            return value

        model.get_loss_dict = losses'''
        if text.count(old)!=1:raise RuntimeError('Nonunique zero-feature insertion')
        text=text.replace(old,new)
    return text


def prepare(repo,stage,graph_zero=False):
    if stage.exists():raise RuntimeError('Preserve interaction campaign')
    parent=read(PARENT/'PLAN.json')
    for name,digest in parent['source_sha256'].items():assert sha(PARENT/'source'/name)==digest
    stage.mkdir(parents=True);stage=stage.resolve();source=stage/'source'
    shutil.copytree(PARENT/'source',source,ignore=shutil.ignore_patterns('__pycache__'))
    path=source/'scripts/run_validation_budget_components.py';original=path.read_text();derived=derive_runner(original,graph_zero);compile(derived,str(path),'exec');path.write_text(derived)
    shutil.copyfile(__file__,source/'scripts'/Path(__file__).name)
    # Keep the already frozen orchestration engine; its scientific worker reads
    # all arms/seeds from the new pinned specs. No old study is edited.
    write(source/'INTERACTION_DERIVATION.json',dict(parent=str(PARENT),parent_runner_sha256=sha(PARENT/'source/scripts/run_validation_budget_components.py'),
        changes=['route declared training seed','disabled_repeat has exact same cache/bypass path as disabled','error-label correction only']+(['live feature graph, actual feature gradient explicitly zeroed after raw audit'] if graph_zero else []),
        feature_weights=[1e-5],feature_schedule='Every step from0, same as original discovery; not a late-prefix variant',model_implementation_changed=False))
    frozen={str(p.relative_to(source)):sha(p) for p in source.rglob('*') if p.is_file()}
    manifest=read(MANIFEST);cases={};tasks=[]
    for protocol in ['reconstruction','heldout']:
        old=read(Path(parent['cases'][protocol+'_100'])/'spec.json')
        for seed in ([42] if graph_zero else [42,43,44]):
            name=f'{protocol}_s{seed}';case=stage/'cases'/name;case.mkdir(parents=True);(case/'source').symlink_to(source,target_is_directory=True)
            cell=next(c for c in manifest['cells'] if c['cell_id']==f't02_100_{protocol}_wriva_splatfacto_seed{seed}')
            reference=Path(cell['output'])/'initialization.json';assert read(reference)['seed']==seed
            arms={'feature_graph_zero':dict(**knobs(beta=1e-5),feature_graph_zero=True)} if graph_zero else PAIRS if seed==42 else REPLICATION
            spec=copy.deepcopy(old);spec.update(tag=stage.name,training_seed=seed,reference_initialization=str(reference),arms=arms,
                source_sha256=frozen,full_steps=30000,canary_steps=601,reporting_test_scored=False,
                input_sha256={**old['input_sha256'],str(reference):sha(reference),str(MANIFEST):sha(MANIFEST)})
            write(case/'spec.json',spec);cases[name]=str(case)
            tasks += [dict(case=name,arm=a,protocol=protocol,budget=100,seed=seed,block='missing_pairs' if seed==42 else 'feature_replication') for a in arms]
    assert len(tasks)==(2 if graph_zero else 32)
    plan=dict(stage=str(stage),cases=cases,tasks=tasks,canary_tasks=tasks,source_sha256=frozen,case_sha256={v:sha(Path(v)/'spec.json') for v in cases.values()},
        intended_full_fits=len(tasks),feature_active_fits=2 if graph_zero else 8,canary_steps=601,full_steps=30000,
        graph_zero_control=graph_zero,
        missing_pairs='Weighted-L1+feature and saliency-density+feature at beta1e-5; each compared to its zero-feature component and exact repeat in seed42, both exposure tracks.',
        replication='Locked feature-only beta1e-5 on seeds43/44, native/native-repeat/disabled/disabled-repeat controls, both exposure tracks.',
        fixed_parameters=dict(feature_beta=1e-5,saliency_l1_lambda=1.,densification_lambda=2.,feature_target='matched training GT',saliency='Original single-image activation-derived'),
        confirmation='No automatic sweep, best-seed filtering, reporting-test selection or positive-claim release. Dense and heldout reported separately.',
        resource_stop=5000000,algorithmic_point_cap=False,reporting_test_scored=False,automatic_method_promotion=False)
    write(stage/'PLAN.json',plan)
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
    cmd=[engine.PYTHON,str(source/'scripts'/Path(__file__).name),'--stage',str(stage),'--phase']
    for phase in ['canary','full']:(stage/(phase+'.sh')).write_text(shell+shlex.join(cmd+[phase,'--task'])+' "$SLURM_ARRAY_TASK_ID"\n')
    for phase in ['verify','collect']:(stage/(phase+'.sh')).write_text(shell+shlex.join(cmd+[phase])+'\n')
    write(stage/'execution.json',dict(status='prepared',jobs={},plan_sha256=sha(stage/'PLAN.json')))
    (repo.parents[1]/'local_artifacts/fsgr_research'/stage.name).symlink_to(stage,target_is_directory=True)


def verify(stage):
    p,_=engine.checked(stage);groups={}
    for t in p['tasks']:
        case=Path(p['cases'][t['case']]);out=case/('canary_'+t['arm'])
        path=out/'initial_state_audit.json'
        if not path.exists():continue  # engine retains failed cells, never replaces them.
        initial=read(path)
        if t['case'] not in groups:groups[t['case']]=initial
        if initial!=groups[t['case']]:raise RuntimeError('Initial complete-audit mismatch within '+t['case'])
        spec=read(case/'spec.json')
        if spec['arms'][t['arm']].get('feature_graph_zero') and (out/'component_audit.json').exists():
            stats=read(out/'component_audit.json')['statistics']
            assert stats['zero_feature_gradient_steps']==601 and stats['actual_feature_rgb_gradient_norm_after_zero']==0
    write(stage/'INITIAL_STATE_PARITY.json',dict(cases=list(groups),exact_matching=True,scope='Pre-update parameters/camera order/RNG/optimizer/scheduler/scaler/native fields; subsequent CUDA variability measured by repeats'))
    engine.verify(stage)


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--stage',type=Path,required=True);ap.add_argument('--repo',type=Path,default=Path(__file__).resolve().parents[2]);ap.add_argument('--prepare',action='store_true');ap.add_argument('--submit',action='store_true');ap.add_argument('--feature-graph-zero-only',action='store_true');ap.add_argument('--phase',choices=['canary','full','verify','collect']);ap.add_argument('--task',type=int);a=ap.parse_args()
    if a.prepare:prepare(a.repo,a.stage,a.feature_graph_zero_only)
    if a.submit:
        p,e=engine.checked(a.stage)
        if e['jobs']:raise RuntimeError('Already submitted')
        e['jobs']['canary']=engine.launch(a.stage,'canary',True,f'0-{len(p["tasks"])-1}%4');e['jobs']['verify']=engine.launch(a.stage,'verify',dependency='afterany:'+e['jobs']['canary']['job_id']);e['status']=str(len(p['tasks']))+'correctness_canaries_submitted';write(a.stage/'execution.json',e);print(json.dumps(e))
    elif a.phase in ['canary','full']:engine.worker(a.stage,a.phase,a.task)
    elif a.phase=='verify':verify(a.stage)
    elif a.phase=='collect':engine.collect(a.stage)
