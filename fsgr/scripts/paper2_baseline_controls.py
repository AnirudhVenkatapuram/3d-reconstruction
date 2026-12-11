"""Frozen native/FSGR-disabled seed controls; training-camera parity diagnostics."""
from pathlib import Path
import argparse, copy, datetime, hashlib, json, os, random, runpy, shlex, shutil, subprocess, sys

PYTHON='/home/qzf7nj/.conda/envs/ns2/bin/python'
DREAMSIM='/scratch/qzf7nj/conda/envs/fsgr_dreamsim_recovery/bin/python'
TAG='20261028_wriva_baseline_controls_v1'
BASE=Path('/scratch/qzf7nj/wriva/fsgr_research/20261028_wriva_original_components_v2')
MANIFEST=Path('/scratch/qzf7nj/wriva/paper1_v2/hardware/20261028_a6000_harmonization_v1/effective_manifest.json')
def read(p): return json.loads(Path(p).read_text())
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write(p,v): Path(p).parent.mkdir(parents=True,exist_ok=True);Path(p).write_text(json.dumps(v,indent=2)+'\n')

def prepare(stage):
    if stage.exists(): raise RuntimeError('Preserve existing cohort')
    stage.mkdir(parents=True);stage=stage.resolve()
    shutil.copytree(BASE/'source',stage/'source',ignore=shutil.ignore_patterns('__pycache__'))
    shutil.copy2(__file__,stage/'source/scripts/paper2_baseline_controls.py')
    # This new adapter preserves the canonical source and records the two explicit seed adaptations.
    text=(stage/'source/scripts/run_canonical_components.py').read_text()
    old='"--track", spec["protocol"], "--pose-source", "wriva", "--seed", "42", "--iterations", str(iterations),'
    new='"--track", spec["protocol"], "--pose-source", "wriva", "--seed", str(spec["training_seed"]), "--iterations", str(iterations),'
    assert text.count(old)==1;text=text.replace(old,new).replace('Gaussian initialization differs from native seed42','Gaussian initialization differs from declared native seed')
    # Log every sampled training camera and loss without touching graph or RNG.
    old='result = original_iteration(self, step)'
    new='''result = original_iteration(self, step)
        with (output/"training_trace.jsonl").open("a") as trace:
            trace.write(json.dumps(dict(step=step,loss=float(result[0]),losses={key:float(value) for key,value in result[1].items()},count=int(self.pipeline.model.num_points),camera_index=holder.get("camera_index")))+"\\n")'''
    assert text.count(old)==1;text=text.replace(old,new)
    old='model, dm = self.pipeline.model, self.pipeline.datamanager'
    new='''model, dm = self.pipeline.model, self.pipeline.datamanager
        original_next_train = dm.next_train
        def traced_next_train(step):
            camera, batch = original_next_train(step)
            holder["camera_index"] = int(camera.metadata["cam_idx"])
            return camera, batch
        dm.next_train = traced_next_train'''
    assert text.count(old)==1;text=text.replace(old,new)
    (stage/'source/scripts/run_baseline_seed_adapter.py').write_text(text)
    (stage/'inputs').mkdir(exist_ok=True);shutil.copy2(MANIFEST,stage/'inputs/effective_manifest.json')
    frozen={str(p.relative_to(stage/'source')):sha(p) for p in (stage/'source').rglob('*') if p.is_file()}
    tasks=[]
    manifest=read(MANIFEST)
    for seed in [43,44]:
      for protocol in ['reconstruction','heldout']:
        prior=read(BASE/'cases'/protocol/'spec.json')
        cell=next(c for c in manifest['cells'] if c['cell_id']==f't02_100_{protocol}_wriva_splatfacto_seed{seed}')
        reference=Path(cell['output'])/'initialization.json'
        init=read(reference)
        assert init['seed']==seed and init['count']==50000
        case=stage/'cases'/f'{protocol}_seed{seed}';case.mkdir(parents=True)
        (case/'source').symlink_to(stage/'source',target_is_directory=True)
        shutil.copy2(reference,stage/'inputs'/f'{protocol}_seed{seed}_initialization.json')
        prior.update(tag=TAG,training_seed=seed,reference_initialization=str(stage/'inputs'/f'{protocol}_seed{seed}_initialization.json'),source_sha256=frozen)
        prior['input_sha256'][str(reference)]=sha(reference)
        prior['input_sha256'][prior['reference_initialization']]=sha(prior['reference_initialization'])
        prior['manifest_initialization_cell']=cell['cell_id'];prior['manifest_initialization_output']=cell['output']
        write(case/'spec.json',prior)
        for arm in ['native','disabled']: tasks.append(dict(seed=seed,protocol=protocol,arm=arm,case=str(case)))
    # Probe uses independent seed42 setup and only training cameras.
    case=stage/'probe_case';case.mkdir();(case/'source').symlink_to(stage/'source',target_is_directory=True)
    prior=read(BASE/'cases/reconstruction/spec.json');prior['source_sha256']=frozen;write(case/'spec.json',prior)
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
    command=[PYTHON,str(stage/'source/scripts/paper2_baseline_controls.py'),'--stage',str(stage),'--phase']
    for phase in ['probe','worker','collect']:
      (stage/f'{phase}.sh').write_text(shell+shlex.join(command+[phase])+(' --task "$SLURM_ARRAY_TASK_ID"' if phase=='worker' else '')+'\n')
    plan=dict(tag=TAG,stage=str(stage),tasks=tasks,source_sha256=frozen,case_sha256={str(p.relative_to(stage)):sha(p) for p in (stage/'cases').glob('*/spec.json')},probe_spec_sha256=sha(case/'spec.json'),manifest_sha256=sha(MANIFEST),training_steps=30000,initial_count=50000,concurrency=2,reporting_test_scored=False,validation_only=True,resource_policy='Abort when final Gaussian population exceeds5M; preserve failures; no quality stopping',adaptations=['CLI --seed uses declared training_seed','reference hashes compare declared seed initialization','training trace records each loss/camera/count without RNG or graph changes'])
    write(stage/'PLAN.json',plan)
    write(stage/'execution.json',dict(status='prepared',jobs={},plan_sha256=sha(stage/'PLAN.json'),batch_sha256={p.name:sha(p) for p in stage.glob('*.sh')}))
    alias=Path('/home/qzf7nj/nerf/local_artifacts/fsgr_research')/TAG
    if alias.exists() or alias.is_symlink():raise RuntimeError('Preserve existing alias')
    alias.symlink_to(stage,target_is_directory=True)
    return plan

def checked(stage):
    plan=read(stage/'PLAN.json');receipt=read(stage/'execution.json')
    assert sha(stage/'PLAN.json')==receipt['plan_sha256']
    for name,digest in plan['source_sha256'].items():assert sha(stage/'source'/name)==digest,name
    for name,digest in plan['case_sha256'].items():assert sha(stage/name)==digest,name
    for name,digest in receipt['batch_sha256'].items():assert sha(stage/name)==digest,name
    assert sha(stage/'probe_case/spec.json')==plan['probe_spec_sha256']
    return plan,receipt

def sbatch(stage,name,gpu=False,array=None,dep=None):
    (stage/'logs').mkdir(exist_ok=True)
    command=['sbatch','--parsable','--account=ml_at_uva','--partition='+('gpu' if gpu else 'standard'),'--cpus-per-task='+('4' if gpu else '2'),'--mem='+('32G' if gpu else '16G'),'--time='+('02:00:00' if name=='worker' else '00:30:00'),'--job-name=p2_baseline_'+name,'--output='+str(stage/'logs'/f'{name}_%A_%a.out'),'--error='+str(stage/'logs'/f'{name}_%A_%a.err')]
    if gpu:command+=['--constraint=a6000','--gres=gpu:1']
    if array:command+=['--array='+array]
    if dep:command+=['--dependency='+dep,'--kill-on-invalid-dep=yes']
    command+=[str(stage/f'{name}.sh')]
    return dict(job_id=subprocess.check_output(command,text=True).strip().split(';')[0],command=command)

def probe(stage):
    checked(stage)
    import numpy as np, torch
    from nerfstudio.configs.method_configs import method_configs
    from nerfstudio.models.splatfacto import SplatfactoModel
    from nerfstudio.engine.trainer import Trainer
    from fsgr.config import FsgrModelConfig
    from fsgr.model import FsgrModel
    assert torch.cuda.get_device_name()=='NVIDIA RTX A6000'
    native=method_configs['splatfacto'];cfg=FsgrModelConfig()
    for key,value in vars(native.pipeline.model).items():
      if key!='_target':setattr(cfg,key,copy.deepcopy(value))
    cfg.guidance_mode='activation';cfg.alpha=1.;cfg.beta=0.;cfg.saliency_weighted_l1=False;cfg.densify_saliency_lambda=0.;cfg.max_gaussians=0;cfg.enable_perceptual_loss=False;cfg.feature_cache_dir=None;cfg.reconstruction_objective='stock';cfg.output_depth_during_training=False
    native.pipeline.model=cfg
    spec=read(stage/'probe_case/spec.json');output=stage/'probe_case/probe'
    def snapshot():return (random.getstate(),np.random.get_state(),torch.get_rng_state().clone(),[s.clone() for s in torch.cuda.get_rng_state_all()])
    def restore(s):random.setstate(s[0]);np.random.set_state(s[1]);torch.set_rng_state(s[2]);torch.cuda.set_rng_state_all(s[3])
    def compare(a,b):
      if a is None or b is None:return dict(both_none=a is None and b is None,equal=a is None and b is None)
      d=(a-b).abs();return dict(equal=torch.equal(a,b),finite=bool(torch.isfinite(a).all() and torch.isfinite(b).all()),max_absolute=float(d.max()),l2=float(d.norm()),relative_l2=float(d.norm()/a.norm().clamp_min(1e-30)),reference_l2=float(a.norm()))
    def train(self):
      model=self.pipeline.model;dm=self.pipeline.datamanager;self.pipeline.train()
      state=copy.deepcopy(model.state_dict());reference=read(spec['reference_initialization'])
      hashes={k:hashlib.sha256(v.detach().cpu().numpy().tobytes()).hexdigest() for k,v in model.gauss_params.items()}
      assert hashes==reference['parameters_sha256']
      rows=[]
      # First five cameras sampled by the actual training sampler; never val/test loaders.
      cameras=[dm.next_train(0) for _ in range(5)]
      for step in [0,600,3000]:
       for camera,batch in cameras:
        rng=snapshot();results=[]
        for mode in ['native','native_repeat','disabled']:
          restore(rng);model.load_state_dict(state);model.zero_grad(set_to_none=True);model.strategy_state=model.strategy.initialize_state(scene_scale=1.0);model.step=step;model.optimizers=self.optimizers.optimizers
          klass=type(model)
          if mode.startswith('native'):model.__class__=SplatfactoModel
          try:
            outputs=model.get_outputs(copy.deepcopy(camera));metrics=model.get_metrics_dict(outputs,batch);losses=model.get_loss_dict(outputs,batch,metrics)
            total=sum(losses.values());total.backward();projected=model.info['means2d']
            result=dict(outputs={k:v.detach().cpu().clone() for k,v in outputs.items() if isinstance(v,torch.Tensor)},losses={k:v.detach().cpu().clone() for k,v in losses.items()},gradients={k:None if v.grad is None else v.grad.detach().cpu().clone() for k,v in model.gauss_params.items()},means2d_grad=None if projected.grad is None else projected.grad.detach().cpu().clone(),means2d_absgrad=None if getattr(projected,'absgrad',None) is None else projected.absgrad.detach().cpu().clone())
            results.append(result)
          finally:model.__class__=klass
        comparisons={}
        for label,index in [('native_repeat',1),('disabled',2)]:
          a,b=results[0],results[index];comparisons[label]={group:{key:compare(value,b[group][key]) for key,value in a[group].items()} for group in ['outputs','losses','gradients']}
          for key in ['means2d_grad','means2d_absgrad']:comparisons[label][key]=compare(a[key],b[key])
        rows.append(dict(step=step,camera_index=int(camera.metadata['cam_idx']),stem=Path(dm.train_dataset.image_filenames[int(camera.metadata['cam_idx'])]).stem,comparisons=comparisons))
      # Exercise both post-backward dispatch paths against a recording native strategy.
      # This isolates whether the subclass clears or changes any native ADC input.
      recorded=[];strategy_method=model.strategy.step_post_backward
      def recorded_post(**kwargs):
        recorded.append(dict(step=kwargs['step'],packed=kwargs['packed'],params_same=kwargs['params'] is model.gauss_params,state_same=kwargs['state'] is model.strategy_state,info_same=kwargs['info'] is model.info,optimizer_same=kwargs['optimizers'] is model.optimizers,gradients={k:None if v.grad is None else hashlib.sha256(v.grad.detach().cpu().numpy().tobytes()).hexdigest() for k,v in model.gauss_params.items()},projected_grad=hashlib.sha256(model.info['means2d'].grad.detach().cpu().numpy().tobytes()).hexdigest()))
      model.strategy.step_post_backward=recorded_post
      callback_rng=snapshot()
      SplatfactoModel.step_post_backward(model,model.step)
      restore(callback_rng)
      FsgrModel.step_post_backward(model,model.step)
      model.strategy.step_post_backward=strategy_method
      callback_equal=recorded[0]==recorded[1]
      # Native loss/output exactness and gradient comparison use observed CUDA repeat baseline.
      passed=callback_equal
      for row in rows:
        c=row['comparisons'];row['gradient_excess_over_repeat']={}
        for group in ['outputs','losses']:
          passed=passed and all(v['equal'] for v in c['disabled'][group].values())
        for key,value in c['disabled']['gradients'].items():
          control=c['native_repeat']['gradients'][key]
          if 'max_absolute' in value:
            allowance=max(control['max_absolute']*4,1e-7)
            ok=value['max_absolute']<=allowance and value['finite']
            row['gradient_excess_over_repeat'][key]=dict(passed=ok,allowance=allowance,disabled=value['max_absolute'],repeat=control['max_absolute']);passed=passed and ok
          else:passed=passed and value['both_none']
        for key in ['means2d_grad','means2d_absgrad']:
          v,cntl=c['disabled'][key],c['native_repeat'][key]
          ok=v.get('both_none',False) if 'max_absolute' not in v else v['finite'] and v['max_absolute']<=max(cntl['max_absolute']*4,1e-7)
          passed=passed and ok
      write(stage/'PARITY_PROBE.json',dict(status='passed' if passed else 'difference_detected',gpu=torch.cuda.get_device_name(),initialization_sha256=hashes,rows=rows,training_cameras_only=True,restored_rng=True,same_parameter_state=True,all_native_losses_compared=True,gradient_control='native/native CUDA repeat; disabled maximum difference <=max(4*repeat,1e-7)',callback_dispatch=dict(equal=callback_equal,native=recorded[0],disabled=recorded[1],scope='Native strategy input identity and retained gradients; strategy implementation is shared'),callback_inspection=dict(native_strategy=not model._using_feature_strategy,disabled_has_no_feature_cache=model._feature_cache is None,native_post_backward_delegated_without_gradient_clear=not model._using_feature_strategy),reporting_test_scored=False))
    Trainer.train=train
    runner=stage/'source/scripts/paper1_v2_run.py'
    sys.argv=[str(runner),'--pack',spec['pack'],'--output',str(output),'--renderer','splatfacto','--track','reconstruction','--pose-source','wriva','--seed','42','--iterations','1','--execute','--skip-eval']
    runpy.run_path(str(runner),run_name='__main__')

def worker(stage,index):
    plan,_=checked(stage)
    result=read(stage/'PARITY_PROBE.json')
    if result['status']!='passed':raise RuntimeError('Parity diagnostic requires investigation; no repeats released')
    t=plan['tasks'][index];scripts=stage/'source/scripts'
    subprocess.run([PYTHON,str(scripts/'run_baseline_seed_adapter.py'),'--run-dir',t['case'],'--arm',t['arm']],check=True)
    subprocess.run([PYTHON,str(scripts/'validate_depth_control.py'),t['case'],t['arm']],check=True)
    validation=Path(t['case'])/t['arm']/'validation'
    assert read(validation/'metrics.json')['num_images']==5
    subprocess.run([DREAMSIM,str(scripts/'paper1_v2_dreamsim.py'),'--evaluation',str(validation)],check=True)

def collect(stage):
    plan,_=checked(stage);rows=[]
    for t in plan['tasks']:
      directory=Path(t['case'])/t['arm'];row=dict(task=t,status='missing_or_interrupted')
      for name in ['RESOURCE_FAILURE.json','EXECUTION_FAILURE.json']:
        if (directory/name).exists():row.update(status=name.removesuffix('.json').lower(),failure=read(directory/name))
      if (directory/'component_audit.json').exists():
        row['audit']=read(directory/'component_audit.json');metric=directory/'validation/metrics_dreamsim.json'
        row.update(status='complete' if metric.exists() else 'validation_missing_or_failed')
        if metric.exists():row['validation']=read(metric)
      rows.append(row)
    seed42=read(BASE/'CHEAP_FULL_RESULTS.json')
    write(stage/'BASELINE_REPEAT_RESULTS.json',dict(status='complete' if all(r['status']=='complete' for r in rows) else 'partial_with_failures_preserved',rows=rows,seed42_comparison=[r for r in seed42['rows'] if r['task']['arm'] in ['native','disabled']],reporting_test_scored=False,no_quality_stopping=True))

def submit(stage):
    _,receipt=checked(stage)
    if receipt['jobs']:raise RuntimeError('Preserve submission')
    receipt['jobs']['probe']=sbatch(stage,'probe',True)
    write(stage/'execution.json',receipt)
    receipt['jobs']['worker']=sbatch(stage,'worker',True,'0-7%2','afterok:'+receipt['jobs']['probe']['job_id'])
    write(stage/'execution.json',receipt)
    receipt['jobs']['collect']=sbatch(stage,'collect',False,dep='afterany:'+receipt['jobs']['worker']['job_id'])
    receipt['status']='probe and eight full seed43/44 native-disabled repeats submitted; gated on parity report';write(stage/'execution.json',receipt)
    print(json.dumps(receipt,indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--stage',type=Path,default=Path('/scratch/qzf7nj/wriva/fsgr_research')/TAG);p.add_argument('--prepare',action='store_true');p.add_argument('--submit',action='store_true');p.add_argument('--phase',choices=['probe','worker','collect']);p.add_argument('--task',type=int);a=p.parse_args()
    if a.prepare:prepare(a.stage)
    if a.submit:submit(a.stage.resolve())
    elif a.phase=='probe':probe(a.stage.resolve())
    elif a.phase=='worker':worker(a.stage.resolve(),a.task)
    elif a.phase=='collect':collect(a.stage.resolve())
