from pathlib import Path
import hashlib,json,shutil,subprocess,shlex

ROOT=Path('/sfs/gpfs/tardis/home/qzf7nj/nerf');REPO=ROOT/'github/jhapl-nerf'
STAGE=Path('/scratch/qzf7nj/wriva/fsgr_research/20261029_shift_mechanism_v1')
BASE=Path('/scratch/qzf7nj/wriva/fsgr_research')
read=lambda p:json.loads(Path(p).read_text())
def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        while block:=f.read(8*1024*1024):h.update(block)
    return h.hexdigest()
if STAGE.exists():raise RuntimeError('Preserve mechanism stage')
STAGE.mkdir();STAGE=STAGE.resolve()
(ROOT/'local_artifacts/fsgr_research'/STAGE.name).symlink_to(STAGE,target_is_directory=True)
parent=BASE/'20261029_t02_dropout_attention_v1'
parent_plan=read(parent/'PLAN.json')
for name,digest in parent_plan['source_sha256'].items():
    if sha(parent/'source'/name)!=digest:raise RuntimeError('Original source changed')
shutil.copytree(parent/'source',STAGE/'source',ignore=shutil.ignore_patterns('__pycache__'))
scripts={}
for name in ['analyze_shift_maps.py','score_shift_counterfactuals.py']:
    shutil.copy2(REPO/'fsgr/scripts'/name,STAGE/'source/scripts'/name);scripts[name]=sha(STAGE/'source/scripts'/name)
shutil.copy2(REPO/'fsgr/fsgr/research/shift_diagnostics.py',STAGE/'source/python/fsgr/research/shift_diagnostics.py')
shutil.copy2(REPO/'fsgr/docs/shift_mechanism_protocol_20261029.md',STAGE/'PROTOCOL.md')
shutil.copy2(ROOT/'local_artifacts/fsgr_research/20261028_attention_visual_assessment_v1/EXPLORATORY_REGIONS.json',STAGE/'REGIONS.json')
spec=read(parent/'cases/seed42/spec.json');pack=Path(spec['pack']);data=read(pack/'transforms.json')
cache=Path(spec['feature_cache_dirs']['attention_error_drop']);shifted=Path(read(BASE/'20261029_t02_dropout_attribution_v1/cases/seed42/spec.json')['feature_cache_dirs']['shifted_attention_error_drop'])
training=set(data['train_filenames']);val=set(data['val_filenames']);reserved=set(data['test_filenames'])
assert len(training)==85 and len(val)==5 and len(reserved)==10 and not training&(val|reserved)
pro=read(cache/'provenance.json')
assert not pro['evaluation_images_intentionally_in_training']
assert all(set(context)<=set(Path(f).stem for f in training) for context in pro['context_membership'].values())
pins={str(p):sha(p) for p in [pack/'transforms.json',cache/'provenance.json',shifted/'provenance.json',STAGE/'REGIONS.json',STAGE/'PROTOCOL.md']}
for name in training:pins[str(pack/name)]=sha(pack/name)
for name in [cache,shifted]:
    for path in name.glob('*.npz'):pins[str(path)]=sha(path)
models=[];pairs=[];weights=None
for seed in [42,43,44]:
    directories={'aligned':parent/f'cases/seed{seed}/attention_error_drop',
                 'shifted':BASE/f'20261029_t02_dropout_attribution_v1/cases/seed{seed}/shifted_attention_error_drop'}
    mm={}
    for label,directory in directories.items():
        m=read(directory/'validation/metrics_dreamsim.json');a=read(directory/'component_audit.json')
        assert a['iterations']==30000 and m['num_images']==5 and not m['reporting_test_scored']
        if weights is not None:assert weights==m['dreamsim_source']['parameter_sha256']
        weights=m['dreamsim_source']['parameter_sha256'];mm[label]=m
        cfg=list(directory.glob('training/**/config.yml'));assert len(cfg)==1
        ckpt=Path(m['checkpoint'])
        models.append(dict(seed=seed,label=label,directory=str(directory),config=str(cfg[0]),config_sha256=sha(cfg[0]),checkpoint=str(ckpt),checkpoint_sha256=sha(ckpt)))
        pins[str(directory/'validation/metrics_dreamsim.json')]=sha(directory/'validation/metrics_dreamsim.json')
    for v in mm['aligned']['per_image']:
        stem=v['image_stem'];s=next(x for x in mm['shifted']['per_image'] if x['image_stem']==stem)
        assert v['ground_truth_sha256']==s['ground_truth_sha256']
        paths=dict(gt=str(directories['aligned']/'validation/pairs'/f'gt_{stem}.png'),aligned=str(directories['aligned']/'validation/pairs'/f'pred_{stem}.png'),shifted=str(directories['shifted']/'validation/pairs'/f'pred_{stem}.png'))
        for key,digest in [('gt',v['ground_truth_sha256']),('aligned',v['prediction_sha256']),('shifted',s['prediction_sha256'])]:
            assert sha(paths[key])==digest;pins[paths[key]]=digest
        pairs.append(dict(seed=seed,stem=stem,**paths,aligned_dreamsim=v['dreamsim'],shifted_dreamsim=s['dreamsim']))
plan=dict(stage=str(STAGE),pack=str(pack),aligned_cache=str(cache),shifted_cache=str(shifted),models=models,validation_pairs=pairs,
    validation_stems=sorted(Path(f).stem for f in val),training_stems=sorted(Path(f).stem for f in training),regions=str(STAGE/'REGIONS.json'),
    scripts=scripts,source_sha256={str(p.relative_to(STAGE/'source')):sha(p) for p in (STAGE/'source').rglob('*') if p.is_file()},
    input_sha256=pins,dreamsim_parameter_sha256=weights,reporting_test_scored=False,posthoc_diagnostic=True)
(STAGE/'PLAN.json').write_text(json.dumps(plan,indent=2)+'\n')
base='#!/bin/bash\nset -euo pipefail\nexport PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 HF_HUB_OFFLINE=1\nexport PYTHONPATH='+shlex.quote(str(STAGE/'source/python'))+'\n'
gpu=base+'module load gcc/11.4.0\nmodule load cuda/12.8.0\n'
jobs={}
for phase,script,python,g in [('maps','analyze_shift_maps.py','/home/qzf7nj/.conda/envs/ns2/bin/python',False),('pixels','score_shift_counterfactuals.py','/scratch/qzf7nj/conda/envs/fsgr_dreamsim_recovery/bin/python',True)]:
    (STAGE/(phase+'.sh')).write_text((gpu if g else base)+shlex.join([python,str(STAGE/'source/scripts'/script),'--plan',str(STAGE/'PLAN.json')])+'\n')
    cmd=['sbatch','--parsable','--account=ml_at_uva','--partition='+('gpu' if g else 'standard'),'--cpus-per-task=4','--mem=16G','--time=00:20:00','--job-name=fsgr_shift_'+phase,'--output='+str(STAGE/(phase+'_%j.out')),'--error='+str(STAGE/(phase+'_%j.err'))]
    if g:cmd+=['--constraint=a6000','--gres=gpu:1']
    cmd+=[str(STAGE/(phase+'.sh'))];jid=subprocess.check_output(cmd,text=True).strip();jobs[phase]=dict(job_id=jid,command=cmd)
(STAGE/'execution.json').write_text(json.dumps(dict(jobs=jobs,plan_sha256=sha(STAGE/'PLAN.json')),indent=2)+'\n')
print(json.dumps({k:v['job_id'] for k,v in jobs.items()}))
