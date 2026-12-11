"""CPU-only config import/build inspection: no Trainer/setup/render/training."""
import json,os,sys,traceback
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'eight_arm_worker_v1'))
from pinned_driver import validate_source_plan,load_runtime_dependencies,build_driver,launch
from worker_skeleton import NotReleased

cap=sys.argv[1]; root=Path('/scratch/qzf7nj/wriva/fsgr_research')/f'20261101_{cap}_paired_growth_attribution_v1';plan=root/'PLAN.json'
plan_sha={'t02':'73134e36e68a0a82842002f2a5e444b760c88a96a2110fc81976880f0bedef5b','t04':'5243481ae7a46a61895e102da64f4483f8e8a5411092d5fdcae654a60da17b37'}[cap]
metadata={'t02':{42:'1b3fd659e0b3640442038cedf0db2359587cc9999f4262bc6b5105987af65b68',43:'32d3f141a0cdfcfb95b4bbe08d21f632c29b15493fbc57ad38e23f5f20cc3041'},'t04':{42:'b1c19e3d46c640e3ac57b97c5d24174eaf2793dac0e5193165e8f07a3bc64159',43:'28289ac48e714811f2129a146ce264ee3a5e782ac00459ca2f8d2406c3a48940'}}[cap]
report={'capture':cap,'job_id':os.environ.get('SLURM_JOB_ID'),'cuda_visible_devices':os.environ.get('CUDA_VISIBLE_DEVICES'),'source_plan_sha256':plan_sha,'rows':[],'trainer_setup_called':False,'gpu_used':False}
try:
    if os.environ.get('CUDA_VISIBLE_DEVICES')!='':raise RuntimeError('CUDA not explicitly hidden')
    source=validate_source_plan(plan,plan_sha)
    deps=load_runtime_dependencies(source)
    import torch
    report['cuda_available']=torch.cuda.is_available()
    if report['cuda_available']:raise RuntimeError('CUDA unexpectedly available')
    for seed in (42,43):
      for arm in ('N','Z','S','F','R','A','T','FA'):
        task=dict(capture=cap,arm=arm,prefixdir=str(root/'prefixes'/f'seed{seed}'),prefix_metadata_sha256=metadata[seed])
        cfg,trainer,info=build_driver(task,deps)
        model=cfg.pipeline.model
        if cfg._target is not trainer or info['execution']!='HARD_BLOCKED':raise RuntimeError('paused trainer target mismatch')
        feat=arm in ('S','F','R','FA')
        if arm=='N':
            if model._target is not deps.native_class:raise RuntimeError('native target mismatch')
        else:
            if model._target is not deps.wrapper_class:raise RuntimeError('wrapper target mismatch')
            if model.enable_perceptual_loss!=feat or model.beta!=(1e-5 if feat else 0.) or model.saliency_weighted_l1:raise RuntimeError('arm objective configuration mismatch')
            if feat and (model.perceptual_target_source!='matched_gt' or model.perceptual_token_layer!=-1 or model.perceptual_render_size!=518):raise RuntimeError('feature teacher config mismatch')
        report['rows'].append({'seed':seed,'arm':arm,'model_target':model._target.__name__,'paused_target':cfg._target.__name__,'feature_enabled':feat,'policy':info['policy']})
    try:launch()
    except NotReleased:report['launch_guard_passed']=True
    else:raise RuntimeError('launch was not blocked')
    report['status']='CONFIG_ONLY_PASS'
except BaseException as error:
    report.update(status='FAILED',error=repr(error),traceback=traceback.format_exc())
out=Path(__file__).parent/f'{cap}_RESULTS.json'
if out.exists():raise RuntimeError('preserve previous result')
out.write_text(json.dumps(report,indent=2)+'\n')
if report['status']!='CONFIG_ONLY_PASS':raise SystemExit(1)
