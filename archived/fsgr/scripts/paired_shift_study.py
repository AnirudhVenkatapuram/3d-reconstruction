"""Complete-state attention placement forks; fixed validation-only campaign."""
from pathlib import Path
import argparse, copy, hashlib, json, os, runpy, shlex, shutil, subprocess, sys

PYTHON='/home/qzf7nj/.conda/envs/ns2/bin/python'
METRIC='/scratch/qzf7nj/conda/envs/fsgr_dreamsim_recovery/bin/python'
PARENT=Path('/scratch/qzf7nj/wriva/fsgr_research/20261029_t02_dropout_attribution_v1')
ARMS={
    'disabled':dict(density=0.,dropout=0.,map='aligned',mode='error_only'),
    'disabled_repeat':dict(density=0.,dropout=0.,map='aligned',mode='error_only'),
    'drop_only':dict(density=0.,dropout=.1,map='aligned',mode='error_only'),
    'error_drop':dict(density=.25,dropout=.1,map='aligned',mode='error_only'),
    'aligned':dict(density=.25,dropout=.1,map='aligned',mode='attention_error'),
    'aligned_repeat':dict(density=.25,dropout=.1,map='aligned',mode='attention_error'),
    'vertical':dict(density=.25,dropout=.1,map='vertical',mode='attention_error'),
    'horizontal':dict(density=.25,dropout=.1,map='horizontal',mode='attention_error'),
    'shifted':dict(density=.25,dropout=.1,map='shifted',mode='attention_error'),
    'residual':dict(density=.25,dropout=.1,map='residual',mode='attention_error'),
    'template':dict(density=.25,dropout=.1,map='template',mode='attention_error'),
}


def read(p):return json.loads(Path(p).read_text())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write(p,d):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(d,indent=2)+'\n')


def checked(stage):
    stage=Path(stage);p=read(stage/'PLAN.json');e=read(stage/'execution.json')
    if sha(stage/'PLAN.json')!=e['plan_sha256']:raise RuntimeError('Plan changed')
    for name,digest in p['source_sha256'].items():
        if sha(stage/'source'/name)!=digest:raise RuntimeError('Frozen source changed '+name)
    for name,digest in p['input_sha256'].items():
        if sha(name)!=digest:raise RuntimeError('Frozen input changed '+name)
    return p,e


def launch(stage,phase,gpu=False,array=None,dependency=None):
    stage=Path(stage)
    cmd=['sbatch','--parsable','--account=ml_at_uva','--partition='+('gpu' if gpu else 'standard'),
        '--cpus-per-task='+('4' if gpu else '2'),'--mem='+('32G' if gpu else '16G'),
        '--time='+('01:30:00' if phase=='full' else '00:20:00'),
        '--job-name=fsgr_paired_shift_'+phase,'--output='+str(stage/(phase+'_%A_%a.out')),
        '--error='+str(stage/(phase+'_%A_%a.err'))]
    if gpu:cmd+=['--constraint=a6000','--gres=gpu:1']
    if array:cmd+=['--array='+array]
    if dependency:cmd+=['--dependency='+dependency,'--kill-on-invalid-dep=yes']
    cmd+=[str(stage/(phase+'.sh'))]
    result=subprocess.run(cmd,text=True,capture_output=True,check=True)
    return dict(job_id=result.stdout.strip().split(';')[0],command=cmd)


def prepare(repo,stage):
    import numpy as np
    from fsgr.research.shift_controls import positional_controls
    if stage.exists():raise RuntimeError('Preserve existing paired stage')
    parent=read(PARENT/'PLAN.json');spec=read(Path(parent['cases']['42'])/'spec.json')
    for name,digest in parent['source_sha256'].items():
        if sha(PARENT/'source'/name)!=digest:raise RuntimeError('Parent source changed')
    stage.mkdir(parents=True);stage=stage.resolve()
    shutil.copytree(PARENT/'source',stage/'source',ignore=shutil.ignore_patterns('__pycache__'))
    for rel in ['fsgr/research/paired_state.py','fsgr/research/controls.py','fsgr/research/shift_controls.py']:
        shutil.copyfile(repo/'fsgr'/rel,stage/'source/python'/rel)
    shutil.copyfile(__file__,stage/'source/scripts/paired_shift_study.py')
    pack=Path(spec['pack']);data=read(pack/'transforms.json');train={Path(x).stem for x in data['train_filenames']}
    assert len(train)==85 and not set(data['train_filenames'])&set(data['val_filenames']+data['test_filenames'])
    cache=Path(spec['feature_cache_dirs']['shifted_attention_error_drop'])
    old=Path(parent['parent_stage'])/'inputs/cache_manifest.json';manifest=read(old)
    aligned=Path(manifest['maps']['attention']['path'])
    offsets=read(cache/'provenance.json')['cyclic_shifts']
    maps={}
    for stem in sorted(train):
        with np.load(aligned/(stem+'.npz')) as z:maps[stem]=z['saliency'].copy()
    guides=stage/'guides';guides.mkdir()
    for stem,variants in positional_controls(maps,offsets):
        with np.load(cache/(stem+'.npz')) as z:assert np.array_equal(variants['shifted'],z['saliency'])
        np.savez_compressed(guides/(stem+'.npz'),**variants)
    frozen={str(p.relative_to(stage/'source')):sha(p) for p in (stage/'source').rglob('*') if p.is_file()}
    pins={str(pack/'transforms.json'):sha(pack/'transforms.json')}
    for x in data['train_filenames']:pins[str(pack/x)]=sha(pack/x)
    for p in guides.glob('*.npz'):pins[str(p)]=sha(p)
    initializations={}
    for seed in [42,43,44]:
        oldspec=read(Path(parent['cases'][str(seed)])/'spec.json');ref=Path(oldspec['reference_initialization'])
        target=stage/'inputs'/f'seed{seed}_initialization.json';target.parent.mkdir(exist_ok=True);shutil.copyfile(ref,target)
        pins[str(target)]=sha(target);initializations[str(seed)]=str(target)
        case_spec=stage/'full'/f'seed{seed}'/'spec.json'
        write(case_spec,dict(pack=str(pack),reporting_test_scored=False))
        pins[str(case_spec)]=sha(case_spec)
    tasks=[dict(seed=s,arm=a) for s in [42,43,44] for a in ARMS]
    plan=dict(stage=str(stage),pack=str(pack),protocol='heldout',capture='t02',arms=ARMS,tasks=tasks,
        source_sha256=frozen,input_sha256=pins,initializations=initializations,training_stems=sorted(train),
        prefix_final_step=1000,branch_first_step=1001,canary_final_step=2200,full_final_step=29999,
        resource_stop=5000000,algorithmic_point_cap=False,reporting_test_scored=False,
        primary_contrasts=['vertical vs aligned and aligned_repeat','horizontal vs aligned and aligned_repeat','shifted vs both aligned controls',
            'residual vs template and aligned controls','guided arms vs error_drop,drop_only,disabled and disabled_repeat'],
        guide_definitions=dict(residual='rank(aligned rank map minus row mean of other84 training rank maps)',
            template='rank(pixelwise mean of other84 training rank maps)',shift='Exact same predetermined shifts as prior study; axis-only controls preserve histogram'),
        intervention='Native/FSGR-disabled prefix0–1000. Restore complete state, verify common no-update first forward, then install branch strategy. Feature/L1 objectives off. Opacity dropout ramps1001–2000.',
        lineage='Prefix ancestor ID stored as an extra strategy-state tensor, propagated by stock duplicate/split/remove operations in every arm; no change to candidate selection.',
        independent_scene_claim=False,automatic_method_promotion=False,correctness_gate_only=True)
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
    shell+='export PYTHONPATH='+shlex.quote(str(stage/'source/python'))+'\n'
    command=[PYTHON,str(stage/'source/scripts/paired_shift_study.py'),'--stage',str(stage),'--phase']
    for phase in ['canary','full']:
        (stage/(phase+'.sh')).write_text(shell+shlex.join(command+[phase,'--task'])+' "$SLURM_ARRAY_TASK_ID"\n')
    for phase in ['verify','collect']:
        (stage/(phase+'.sh')).write_text(shell+shlex.join(command+[phase])+'\n')
    write(stage/'execution.json',dict(status='prepared',jobs={},plan_sha256=sha(stage/'PLAN.json')))
    alias=repo.parents[1]/'local_artifacts/fsgr_research'/stage.name;alias.symlink_to(stage,target_is_directory=True)
    return stage


def worker(stage,seed,arm,final_step):
    import numpy as np
    import torch
    import nerfstudio.models.splatfacto as native_module
    from nerfstudio.configs.method_configs import method_configs
    from nerfstudio.engine.trainer import Trainer
    from nerfstudio.engine.callbacks import TrainingCallbackLocation
    import nerfstudio.scripts.train as native_train
    from fsgr.config import FsgrModelConfig
    from fsgr.model import FsgrModel
    from fsgr.research.paired_state import capture_sidecar,restore_sidecar,restore_rng,component_digests,state_digest
    from fsgr.research.controls import rebind_loaded_optimizer_parameters
    from fsgr.research.gaussian_dropout import mask_opacities,scheduled_probability
    from fsgr.research.attention_priority import attention_error_priority
    from fsgr.feature_steered_strategy import make_feature_steered_strategy
    import gsplat.strategy.ops as operations
    import gsplat.strategy.default as default_strategy
    p,_=checked(stage);stage=Path(stage)
    if torch.cuda.get_device_name()!='NVIDIA RTX A6000':raise RuntimeError('A6000 required')
    torch.set_num_threads(4)
    prefix=arm=='prefix';out=stage/('canary' if final_step==2200 or prefix and seed==42 and not (stage/'CANARIES_PASSED.json').exists() else 'full')/f'seed{seed}'/arm
    # Prefixes are shared by correctness and full jobs, never recreated.
    if prefix:out=stage/'prefixes'/f'seed{seed}'
    if out.exists():raise RuntimeError('Preserve existing output '+str(out))
    # The immutable native worker owns output creation and refuses an existing
    # directory. Our audit files are written only after it creates that folder.
    prefixdir=stage/'prefixes'/f'seed{seed}'
    knobs=dict(density=0.,dropout=0.,map='aligned',mode='error_only') if prefix else p['arms'][arm]
    cfg=method_configs['splatfacto'];model_config=FsgrModelConfig()
    for key,value in vars(cfg.pipeline.model).items():
        if key!='_target':setattr(model_config,key,copy.deepcopy(value))
    model_config.guidance_mode='activation';model_config.beta=0.;model_config.enable_perceptual_loss=False
    model_config.saliency_weighted_l1=False;model_config.densify_saliency_lambda=0.;model_config.feature_cache_dir=None
    model_config.output_depth_during_training=False;cfg.pipeline.model=model_config
    holder={'active':False};first={};cache={};growth=[];events=dict(masked_steps=0,priority_steps=0,full_dropout_seen=False)
    reference=read(p['initializations'][str(seed)])
    original_render=native_module.rasterization
    def render(*args,**kwargs):
        m=holder.get('model')
        if holder['active'] and m is not None and m.training:
            probability=scheduled_probability(m.step,maximum=knobs['dropout'])
            kwargs['opacities'],keep=mask_opacities(kwargs['opacities'],probability=probability,seed=seed,step=m.step,training=True)
            if keep is not None:
                if len(keep)!=m.num_points:raise RuntimeError('Dropout index mismatch')
                events['masked_steps']+=1;events['full_dropout_seen']|=probability==knobs['dropout']
        return original_render(*args,**kwargs)
    native_module.rasterization=render
    for name in ['duplicate','split','remove']:
        original=getattr(operations,name)
        def operation(*args,_name=name,_original=original,**kwargs):
            params=kwargs.get('params',args[0] if args else None);state=kwargs.get('state',args[2] if len(args)>2 else None)
            mask=kwargs.get('mask',args[3] if len(args)>3 else None)
            before=len(params['means']);selected=int(mask.sum());m=holder['model']
            if _name!='remove' and before+selected>p['resource_stop']:raise RuntimeError('Shared5M population resource stop')
            rec=dict(step=m.step,operation=_name,before=before,selected=selected)
            if holder['active'] and selected and m.step%1000==0:
                roots=state['research_prefix_ancestor'][mask]
                np.savez_compressed(out/f'growth_{m.step:05d}_{_name}.npz',prefix_ancestor=roots.cpu().numpy(),
                    means=params['means'][mask].detach().cpu().numpy(),scales=params['scales'][mask].detach().exp().cpu().numpy())
            result=_original(*args,**kwargs);rec['after']=len(params['means']);growth.append(rec)
            if 'research_prefix_ancestor' in state and len(state['research_prefix_ancestor'])!=len(params['means']):raise RuntimeError('Lineage indexing mismatch')
            return result
        setattr(operations,name,operation);setattr(default_strategy,name,operation)
    original_setup=Trainer.setup
    def setup(self,*args,**kwargs):
        original_setup(self,*args,**kwargs);holder['trainer']=self;holder['model']=m=self.pipeline.model
        dm=self.pipeline.datamanager;names=[Path(x).stem for x in dm.train_dataset.image_filenames]
        if set(names)!=set(p['training_stems']):raise RuntimeError('Wrong student exposure')
        orig_outputs=m.get_outputs;orig_loss=m.get_loss_dict
        def outputs(camera):
            value=orig_outputs(camera);idx=int(camera.metadata['cam_idx']);holder['stem']=names[idx]
            if not holder['active'] and m.step==1001:first.update(rgb=state_digest(value['rgb']),camera=state_digest(camera),stem=holder['stem'])
            return value
        def losses(outputs,batch,metrics_dict=None):
            value=orig_loss(outputs,batch,metrics_dict)
            if holder['active'] and knobs['density']:
                stem=holder['stem']
                if stem not in cache:
                    with np.load(stage/'guides'/(stem+'.npz')) as z:cache[stem]=torch.from_numpy(z[knobs['map']].astype(np.float32)).to(m.means.device)
                with torch.no_grad():
                    gt=m.composite_with_background(m.get_gt_img(batch['image']),outputs['background']);rgb=outputs['rgb'].detach()
                    if 'mask' in batch:
                        mask=m._downscale_if_required(batch['mask']).to(rgb);gt=gt*mask;rgb=rgb*mask
                    priority,diag=attention_error_priority(cache[stem],rgb,gt,mode=knobs['mode'],patch_grid=(37,37))
                if priority.requires_grad or priority.shape!=rgb.shape[:2]:raise RuntimeError('Detached priority routing failed')
                m.info['saliency_map']=priority;events['priority_steps']+=1
            return value
        m.get_outputs=outputs;m.get_loss_dict=losses
        if prefix:return
        meta=read(prefixdir/'paired_prefix.json')
        if sha(prefixdir/'sidecar.pt')!=meta['sidecar_sha256'] or sha(meta['checkpoint'])!=meta['checkpoint_sha256']:raise RuntimeError('Prefix changed')
        sidecar=torch.load(prefixdir/'sidecar.pt',weights_only=False)
        rebound=rebind_loaded_optimizer_parameters(self);restore_sidecar(self,sidecar);restore_rng(sidecar['rng'])
        if component_digests(self)!=meta['component_digests']:raise RuntimeError('Restored complete state mismatch')
        self.pipeline.train()
        for callback in self.callbacks:callback.run_callback_at_location(1001,location=TrainingCallbackLocation.BEFORE_TRAIN_ITERATION)
        with torch.autocast(device_type='cuda',enabled=self.mixed_precision):self.pipeline.get_train_loss_dict(step=1001)
        if first!=meta['first_forward']:raise RuntimeError('Common pre-intervention forward mismatch')
        restore_sidecar(self,sidecar);restore_rng(sidecar['rng'])
        if component_digests(self)!=meta['component_digests']:raise RuntimeError('Probe changed complete state')
        write(out/'first_forward_verified.json',dict(first_forward=first,component_digests=meta['component_digests'],rebound_groups=rebound,first_forward_before_intervention=True))
        if knobs['density']:
            m.strategy=make_feature_steered_strategy(**vars(m.strategy),saliency_lambda=knobs['density'])
            m.strategy_state['saliency_sum']=None;m.strategy_state['saliency_count']=None
        holder['active']=True
    Trainer.setup=setup
    original_after=Trainer._after_train
    def after(self):
        original_after(self)
        if not prefix:return
        if self.step!=1000:raise RuntimeError('Wrong prefix boundary')
        m=self.pipeline.model;m.strategy_state['research_prefix_ancestor']=torch.arange(m.num_points,device=m.means.device,dtype=torch.int64)
        sidecar=capture_sidecar(self);digests=component_digests(self,sidecar);torch.save(sidecar,out/'sidecar.pt')
        self.pipeline.train()
        for callback in self.callbacks:callback.run_callback_at_location(1001,location=TrainingCallbackLocation.BEFORE_TRAIN_ITERATION)
        with torch.autocast(device_type='cuda',enabled=self.mixed_precision):self.pipeline.get_train_loss_dict(step=1001)
        if set(first)!= {'rgb','camera','stem'}:raise RuntimeError('Missing prefix probe')
        checkpoint=self.checkpoint_dir/'step-000001000.ckpt'
        write(out/'paired_prefix.json',dict(checkpoint=str(checkpoint),checkpoint_sha256=sha(checkpoint),sidecar_sha256=sha(out/'sidecar.pt'),component_digests=digests,first_forward=first,step=1000,next_step=1001))
    Trainer._after_train=after
    original_iteration=Trainer.train_iteration
    def iteration(self,step):
        result=original_iteration(self,step)
        if not torch.isfinite(result[0]):raise FloatingPointError('Nonfinite objective')
        with (out/'training_trace.jsonl').open('a') as f:f.write(json.dumps(dict(step=step,loss=float(result[0]),count=int(self.pipeline.model.num_points),stem=holder.get('stem')))+'\n')
        return result
    Trainer.train_iteration=iteration
    original_main=native_train.main
    def main(config):
        config.steps_per_save=1000
        if prefix:config.max_num_iterations=1001
        else:
            config.load_checkpoint=Path(read(prefixdir/'paired_prefix.json')['checkpoint']);config.load_dir=None;config.load_scheduler=True;config.max_num_iterations=final_step-1000
        return original_main(config)
    native_train.main=main
    runner=stage/'source/scripts/paper1_v2_run.py'
    sys.argv=[str(runner),'--pack',p['pack'],'--output',str(out),'--renderer','splatfacto','--track','heldout','--pose-source','wriva','--seed',str(seed),'--iterations',str(1001 if prefix else final_step+1),'--execute','--skip-eval']
    try:
        runpy.run_path(str(runner),run_name='__main__')
        m=holder['model'];trainer=holder['trainer']
        if read(out/'initialization.json')['parameters_sha256']!=reference['parameters_sha256']:raise RuntimeError('Initial Gaussian mismatch')
        if trainer.step!=(1000 if prefix else final_step):raise RuntimeError('Wrong final step')
        if not prefix:
            if knobs['density'] and events['priority_steps']!=final_step-1000:raise RuntimeError('Priority skipped updates')
            if knobs['dropout'] and not events['full_dropout_seen']:raise RuntimeError('Dropout schedule not exercised')
            np.savez_compressed(out/'final_prefix_ancestry.npz',prefix_ancestor=m.strategy_state['research_prefix_ancestor'].cpu().numpy())
        write(out/'PAIRED_AUDIT.json',dict(status='passed',seed=seed,arm=arm,final_step=trainer.step,gpu=torch.cuda.get_device_name(),events=events,growth=growth,final_gaussians=int(m.num_points),reporting_test_scored=False,full_state_verified=not prefix))
        return out
    except BaseException as error:
        write(out/'FAILURE.json',dict(error=repr(error),seed=seed,arm=arm,no_automatic_retry=True,reporting_test_scored=False));raise


def run_task(stage,phase,index):
    p,_=checked(stage)
    if phase=='canary':seed=42;arm=list(p['arms'])[index];final=2200
    else:task=p['tasks'][index];seed=task['seed'];arm=task['arm'];final=29999
    output=worker(stage,seed,arm,final)
    if phase=='full':
        case=output.parent
        subprocess.run([PYTHON,str(Path(stage)/'source/scripts/validate_depth_control.py'),str(case),arm],check=True)
        subprocess.run([METRIC,str(Path(stage)/'source/scripts/paper1_v2_dreamsim.py'),'--evaluation',str(output/'validation')],check=True)


def verify(stage):
    p,e=checked(stage)
    for arm in p['arms']:
        d=Path(stage)/'canary/seed42'/arm
        audit=read(d/'PAIRED_AUDIT.json');probe=read(d/'first_forward_verified.json')
        if audit['status']!='passed' or audit['final_step']!=2200 or not probe['first_forward_before_intervention']:raise RuntimeError('Failed paired canary '+arm)
    if 'full' in e['jobs']:raise RuntimeError('Full already submitted')
    write(Path(stage)/'CANARIES_PASSED.json',dict(arms=list(p['arms']),full_state_restoration=True,common_first_forward=True,canary_final_step=2200,quality_not_used=True))
    e['jobs']['full']=launch(stage,'full',True,f'0-{len(p["tasks"])-1}%3')
    e['jobs']['collect']=launch(stage,'collect',dependency='afterany:'+e['jobs']['full']['job_id'])
    e['status']='all11canaries_passed_33full_forks_released';write(Path(stage)/'execution.json',e)


def collect(stage):
    p,e=checked(stage);rows=[]
    for t in p['tasks']:
        out=Path(stage)/'full'/f'seed{t["seed"]}'/t['arm'];r=dict(task=t,status='incomplete')
        try:
            audit=read(out/'PAIRED_AUDIT.json');metrics=read(out/'validation/metrics_dreamsim.json')
            if audit['final_step']!=29999 or not audit['full_state_verified']:raise RuntimeError('Invalid endpoint')
            r.update(status='complete',audit=audit,metrics=metrics)
        except Exception as error:r['error']=repr(error)
        rows.append(r)
    write(Path(stage)/'RESULTS.json',dict(rows=rows,reporting_test_scored=False,significance_claim=False,automatic_method_promotion=False))


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--stage',type=Path,required=True);parser.add_argument('--prepare',action='store_true');parser.add_argument('--submit',action='store_true');parser.add_argument('--repo',type=Path,default=Path(__file__).resolve().parents[2]);parser.add_argument('--phase',choices=['prefix','canary','full','verify','collect']);parser.add_argument('--task',type=int);parser.add_argument('--seed',type=int)
    a=parser.parse_args()
    if a.prepare:prepare(a.repo,a.stage)
    if a.submit:
        p,e=checked(a.stage)
        if e['jobs']:raise RuntimeError('Already submitted')
        # One GPU job creates each full-state prefix. Canary jobs depend on seed42.
        shell=(a.stage/'canary.sh').read_text();base=shell[:shell.index(PYTHON)]
        for seed in [42,43,44]:
            script=a.stage/f'prefix{seed}.sh';script.write_text(base+shlex.join([PYTHON,str(a.stage/'source/scripts/paired_shift_study.py'),'--stage',str(a.stage),'--phase','prefix','--seed',str(seed)])+'\n')
            cmd=['sbatch','--parsable','--account=ml_at_uva','--partition=gpu','--constraint=a6000','--gres=gpu:1','--cpus-per-task=4','--mem=32G','--time=00:15:00','--job-name=fsgr_shift_prefix',f'--output={a.stage}/prefix{seed}_%j.out',f'--error={a.stage}/prefix{seed}_%j.err',str(script)]
            if seed!=42:cmd.insert(-1,'--dependency=afterok:'+e['jobs']['prefix42']['job_id']);cmd.insert(-1,'--kill-on-invalid-dep=yes')
            r=subprocess.run(cmd,text=True,capture_output=True,check=True);e['jobs'][f'prefix{seed}']=dict(job_id=r.stdout.strip().split(';')[0],command=cmd)
        deps='afterok:'+':'.join(e['jobs'][f'prefix{s}']['job_id'] for s in [42,43,44])
        e['jobs']['canary']=launch(a.stage,'canary',True,'0-10%3',dependency=deps)
        e['jobs']['verify']=launch(a.stage,'verify',dependency='afterany:'+e['jobs']['canary']['job_id'])
        e['status']='prefixes_and_correctness_canaries_submitted';write(a.stage/'execution.json',e);print(json.dumps(e))
    elif a.phase=='prefix':worker(a.stage,a.seed,'prefix',1000)
    elif a.phase in ['canary','full']:run_task(a.stage,a.phase,a.task)
    elif a.phase=='verify':verify(a.stage)
    elif a.phase=='collect':collect(a.stage)


if __name__=='__main__':main()
