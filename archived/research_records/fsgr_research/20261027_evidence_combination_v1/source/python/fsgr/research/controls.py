"""Ordinary appearance optimization and resumed Splatfacto controls."""
from __future__ import annotations

import copy
import gc
import hashlib
import json
import random
import time
from pathlib import Path

import numpy as np
import torch

from fsgr.research.rendering import FrozenRenderer


def camera_indices(count, seed, steps):
    rng=random.Random(seed);order=[]
    for _ in range(steps):
        if not order:
            order=list(range(count));rng.shuffle(order)
        yield order.pop()


def continuation_config(config, spec, out):
    config=copy.deepcopy(config)
    config.output_dir=out/'native_output'
    config.experiment_name='continued_stock';config.timestamp='resume'
    # This installed Trainer interprets max_num_iterations as ADDITIONAL
    # iterations after loading, not a final absolute step number.
    config.max_num_iterations=spec['steps']
    config.load_dir=Path(spec['checkpoint']).parent;config.load_step=29999
    config.load_checkpoint=None;config.load_scheduler=True
    config.machine.seed=spec['seed'];config.vis='tensorboard'
    config.viewer.quit_on_train_completion=True
    for name in ['steps_per_save','steps_per_eval_batch','steps_per_eval_image','steps_per_eval_all_images']:
        setattr(config,name,10**9)
    if config.get_checkpoint_dir().resolve().is_relative_to(Path(spec['checkpoint']).parent.resolve()):
        raise RuntimeError('Continuation must not write into the source checkpoint directory')
    return config


def rebind_loaded_optimizer_parameters(trainer):
    """Repair native Splatfacto's parameter replacement during checkpoint load.

    Its load_state_dict replaces Gaussian Parameters after Trainer constructs
    optimizers. Rebind the existing optimizer objects (and their state) so
    callbacks and schedulers still refer to the same live optimizer objects.
    No moments, step counters, learning rates or scheduler state are reset.
    """
    changed=[]
    for name,parameters in trainer.pipeline.get_param_groups().items():
        optimizer=trainer.optimizers.optimizers[name]
        old=[p for group in optimizer.param_groups for p in group['params']]
        if len(old)!=len(parameters):raise RuntimeError('Optimizer group length mismatch')
        cursor=0
        for group in optimizer.param_groups:
            replacements=[]
            for previous in group['params']:
                current=parameters[cursor];cursor+=1
                if previous is not current:
                    state=optimizer.state.pop(previous,{})
                    for key,value in state.items():
                        if key in ['exp_avg','exp_avg_sq'] and value.shape!=current.shape:
                            raise RuntimeError('Loaded Adam state does not match current parameter')
                    optimizer.state[current]=state
                    changed.append(name)
                replacements.append(current)
            group['params']=replacements
        trainer.optimizers.parameters[name]=parameters
    return sorted(set(changed))


def optimizer_snapshot(optimizers):
    result={}
    for name,opt in optimizers.optimizers.items():
        steps=[float(state['step']) for state in opt.state.values() if 'step' in state]
        result[name]={'learning_rates':[g['lr'] for g in opt.param_groups],
                      'step_range':[min(steps),max(steps)] if steps else None}
    return result


def rescale_continuation_learning_rates(optimizers, factor):
    """Reduce native update sizes without resetting Adam or schedule counters.

    Scale both current group rates and scheduler base rates so the reduction
    survives the next native scheduler step. Relative group rates are kept.
    """
    import math
    if not math.isfinite(factor) or not 0 < factor <= 1:
        raise ValueError('Continuation LR factor must be finite and in (0,1]')
    if factor == 1:
        return
    for optimizer in optimizers.optimizers.values():
        for group in optimizer.param_groups:
            group['lr'] *= factor
            if 'initial_lr' in group:
                group['initial_lr'] *= factor
    for scheduler in optimizers.schedulers.values():
        scheduler.base_lrs = [value * factor for value in scheduler.base_lrs]
        if hasattr(scheduler, '_last_lr'):
            scheduler._last_lr = [value * factor for value in scheduler._last_lr]


def restart_active_optimizers(optimizers, active):
    if not active:raise ValueError('Restart requires explicit active parameter groups')
    for name in active:
        optimizers.optimizers[name].state.clear()


def geometry_hashes(model):
    return {name:hashlib.sha256(model.gauss_params[name].detach().cpu().numpy().tobytes()).hexdigest()
            for name in ['means','quats','scales','opacities']}


def restrict_gaussian_training(model, groups, start_step):
    """Freeze native attribute groups after density refinement has stopped.

    Adam states remain loaded; parameters without gradients are skipped by
    native optimizer stepping. No post-hoc swapping is used in these controls.
    """
    mapping={'color':{'features_dc','features_rest'},'dc_color':{'features_dc'},'opacity':{'opacities'},
             'shape':{'scales','quats'},'axis_scales':{'scales'},
             'rotation':{'quats'},'centers':{'means'}}
    if not groups or not set(groups)<=set(mapping):raise ValueError('Invalid active attribute groups')
    if start_step<model.strategy.refine_stop_iter:
        raise ValueError('Attribute freezing requires density refinement to have stopped')
    active=set().union(*(mapping[group] for group in groups))
    if set(model.gauss_params)!=set().union(*mapping.values()):
        raise ValueError('Unexpected Gaussian parameters')
    for name,parameter in model.gauss_params.items():
        parameter.requires_grad_(name in active);parameter.grad=None
    # Native pre-backward unconditionally retains projected-mean gradients,
    # even when geometry is frozen and refinement has already stopped. Its
    # post-backward callback is a no-op at every step in this experiment.
    model.strategy.step_pre_backward=lambda *args,**kwargs:None
    return sorted(active)


def gaussian_hashes(model):
    return {name:hashlib.sha256(value.detach().cpu().numpy().tobytes()).hexdigest()
            for name,value in model.gauss_params.items()}


def swap_renderer_attributes(renderer, state, groups):
    """Return a separate renderer with selected attributes from a continuation.

    Gaussian identities/order must be unchanged. These post-hoc interventions
    are not separately retrained models or an additive causal decomposition.
    """
    allowed={'color','opacity','shape','centers'}
    if not set(groups)<=allowed:raise ValueError('Unknown attribute intervention')
    result=copy.deepcopy(renderer)
    if state['means'].shape!=renderer.means.shape:raise ValueError('Gaussian topology mismatch')
    values={}
    if 'color' in groups:
        values['sh']=torch.cat([state['features_dc'][:,None],state['features_rest']],dim=1)
    if 'opacity' in groups:values['opacities']=state['opacities'].sigmoid().squeeze(-1)
    if 'shape' in groups:values.update(scales=state['scales'].exp(),quats=state['quats'])
    if 'centers' in groups:values['means']=state['means']
    for name,value in values.items():
        if value.shape!=getattr(result,name).shape:raise ValueError('Attribute shape mismatch')
        setattr(result,name,value.to(renderer.means.device).detach().clone())
    return result


def attribute_swap_control(spec,out,variant):
    from fsgr.research.pilot import setup,save,evaluate
    pipeline,model,reference,_=setup(spec)
    model.requires_grad_(False)
    checkpoint=torch.load(spec['intervention_checkpoint'],map_location='cpu',mmap=True,weights_only=False)
    if checkpoint['step']!=30599:raise RuntimeError('Wrong continuation checkpoint step')
    state={}
    for name in ['means','quats','scales','opacities','features_dc','features_rest']:
        matches=[key for key in checkpoint['pipeline'] if key.endswith('gauss_params.'+name)]
        if len(matches)!=1:raise RuntimeError('Ambiguous Gaussian checkpoint key')
        state[name]=checkpoint['pipeline'][matches[0]]
    groups=spec['variants'][variant]['swap_groups']
    started=time.perf_counter()
    renderer=swap_renderer_attributes(reference,state,groups).cuda()
    save(out/'training.json',{'seconds':0.,'construction_seconds':time.perf_counter()-started,
        'trainable_parameters':0,'peak_cuda_bytes':torch.cuda.max_memory_allocated(),
        'spec':spec,'variant':variant,'groups':groups,
        'intervention_note':'Post-hoc attribute swap, not additional training. Attributes were jointly optimized in the continuation.',
        'deployment_model_note':'Diagnostic hybrid of base step 29999 and continuation step 30599.'})
    evaluated=copy.deepcopy(spec);evaluated['diagnostic_intervention']=groups
    for split in ['val','test']:
        result=evaluate(pipeline,model,renderer,None,out,evaluated,split,reference_renderer=reference)
        if set(groups)=={'color','opacity','shape','centers'}:
            expected=json.loads((Path(spec['full_native_reference_dir'])/(split+'.json')).read_text())
            previous={row['image_stem']:row for row in expected['per_image']}
            if set(previous)!={row['image_stem'] for row in result['per_image']}:
                raise RuntimeError('Full attribute swap has different evaluation views')
            psnr=max(abs(row['psnr']-previous[row['image_stem']]['psnr']) for row in result['per_image'])
            dreamsim=max(abs(row['dreamsim']-previous[row['image_stem']]['dreamsim']) for row in result['per_image'])
            save(out/(split+'_reference_parity.json'),{'maximum_psnr_difference':psnr,'maximum_dreamsim_difference':dreamsim})
            if psnr>1e-3 or dreamsim>1e-4:raise RuntimeError('Full attribute swap fails native reference parity')


class TrainableSHRenderer(FrozenRenderer):
    def __init__(self,model):
        super().__init__(model)
        sh=self.sh;del self.sh
        self.sh=torch.nn.Parameter(sh.clone())

    def colors(self,camera,bank=None,dense_delta=None):
        from gsplat.cuda._wrapper import spherical_harmonics
        dirs=self.means-camera.camera_to_worlds[0,:3,3]
        return (spherical_harmonics(self.degree,dirs,self.sh)+.5).clamp_min(0)


def appearance_control(spec,out):
    from fsgr.research.pilot import setup,train_view,photo_loss,save,evaluate
    pipeline,model,reference,checkpoint=setup(spec)
    model.requires_grad_(False)
    renderer=TrainableSHRenderer(model).cuda()
    # Native SH uses distinct DC/AC learning rates. Split the trainable tensor
    # into two parameters so Adam can use the original configured rates.
    import yaml
    config=yaml.load(Path(spec['config']).read_text(),Loader=yaml.Loader)
    dc=torch.nn.Parameter(renderer.sh[:, :1].detach().clone())
    ac=torch.nn.Parameter(renderer.sh[:, 1:].detach().clone())
    del renderer.sh
    # The materialized SH tensor is rebuilt each step; only DC/AC are optimized.
    optimizer=torch.optim.Adam([
        {'params':[dc],'lr':config.optimizers['features_dc']['optimizer'].lr},
        {'params':[ac],'lr':config.optimizers['features_rest']['optimizer'].lr}],eps=1e-15)
    log=[];torch.cuda.reset_peak_memory_stats();start=time.perf_counter()
    for step,index in enumerate(camera_indices(len(pipeline.datamanager.train_dataset),spec['seed'],spec['steps'])):
        optimizer.zero_grad(set_to_none=True)
        renderer.sh=torch.cat([dc,ac],dim=1)
        camera,gt,stem=train_view(pipeline,index)
        rgb=renderer(camera);loss=photo_loss(model,rgb,gt)
        loss.backward();optimizer.step()
        if step%20==0 or step==spec['steps']-1:
            row={'step':step,'stem':stem,'photo':float(loss),'elapsed_seconds':time.perf_counter()-start}
            log.append(row);print(row,flush=True)
        del rgb,loss
    torch.cuda.synchronize();seconds=time.perf_counter()-start
    renderer.sh=torch.cat([dc,ac],dim=1).detach()
    torch.save({'kind':'native_full_sh','sh':renderer.sh.cpu(),'base_checkpoint':checkpoint},out/'appearance.pt')
    save(out/'training.json',{'seconds':seconds,'trainable_parameters':dc.numel()+ac.numel(),
        'peak_cuda_bytes':torch.cuda.max_memory_allocated(),'adapter_file_bytes':(out/'appearance.pt').stat().st_size,
        'log':log,'spec':spec,'variant':'native_sh_photo','total_gaussians':len(renderer.means),
        'optimizer':'Restarted Adam; original configured DC/AC learning rates; frozen geometry',
        'learning_rates':[g['lr'] for g in optimizer.param_groups],
        'deployment_model_note':'Replacement full SH appearance, not an additional residual bank.'})
    for split in ['val','test']:
        evaluate(pipeline,model,renderer,None,out,spec,split,reference_renderer=reference)


def stock_control(spec,out,variant='stock_continue'):
    import yaml
    from fsgr.research.pilot import train_view,save,evaluate
    torch.set_num_threads(4);torch.manual_seed(spec['seed']);random.seed(spec['seed']);np.random.seed(spec['seed'])
    config=continuation_config(yaml.load(Path(spec['config']).read_text(),Loader=yaml.Loader),spec,out)
    config.save_config();trainer=config.setup(local_rank=0,world_size=1)
    trainer.setup(test_mode='test')
    if trainer._start_step!=30000:raise RuntimeError('Wrong continuation start step')
    rebound=rebind_loaded_optimizer_parameters(trainer)
    pipeline=trainer.pipeline;model=pipeline.model
    groups=spec['variants'][variant].get('active_groups')
    active=restrict_gaussian_training(model,groups,trainer._start_step) if groups is not None else None
    restarted=spec['variants'][variant].get('restart_adam',False)
    if restarted:restart_active_optimizers(trainer.optimizers,active)
    initial_optimizers=optimizer_snapshot(trainer.optimizers)
    parameter_before=gaussian_hashes(model) if active is not None else None
    model.eval()
    _=pipeline.datamanager.cached_train;_=pipeline.datamanager.cached_eval
    reference=copy.deepcopy(FrozenRenderer(model)).cuda()
    camera,_,_=train_view(pipeline,0)
    with torch.no_grad():
        parity=float((model.get_outputs_for_camera(camera)['rgb']-reference(camera)).abs().max())
    if parity>5e-5:raise RuntimeError('Native continuation reference renderer mismatch')
    fixed_background=spec['variants'][variant].get('fixed_background',False)
    if fixed_background:
        model._get_background_color=lambda:reference.background
    before=geometry_hashes(model)
    order=iter(camera_indices(len(pipeline.datamanager.train_dataset),spec['seed'],spec['steps']))
    current={}
    def next_train(step):
        index=next(order);camera,gt,stem=train_view(pipeline,index)
        batch=dict(pipeline.datamanager.cached_train[index]);batch['image']=gt
        camera.metadata={} if camera.metadata is None else dict(camera.metadata)
        camera.metadata['cam_idx']=index
        current['stem']=stem
        return camera,batch
    pipeline.datamanager.next_train=next_train
    original_iteration=trainer.train_iteration;log=[];iteration_seconds=[]
    def iteration(step):
        torch.cuda.synchronize();started=time.perf_counter()
        result=original_iteration(step)
        torch.cuda.synchronize();iteration_seconds.append(time.perf_counter()-started)
        if (step-30000)%20==0 or step==30000+spec['steps']-1:
            row={'step':step,'stem':current['stem'],'loss':float(result[0]),
                 'elapsed_iteration_seconds':sum(iteration_seconds)}
            log.append(row);print(row,flush=True)
        return result
    trainer.train_iteration=iteration
    torch.cuda.reset_peak_memory_stats();start=time.perf_counter()
    trainer.train();torch.cuda.synchronize();wall=time.perf_counter()-start
    expected=29999+spec['steps']
    if trainer.step!=expected:raise RuntimeError('Wrong continuation final step')
    model.eval();renderer=FrozenRenderer(model).cuda()
    after=geometry_hashes(model)
    final_optimizers=optimizer_snapshot(trainer.optimizers)
    parameter_after=gaussian_hashes(model) if active is not None else None
    if active is not None:
        for name in set(model.gauss_params)-set(active):
            if parameter_before[name]!=parameter_after[name]:raise RuntimeError('Frozen attribute changed')
            if initial_optimizers[name]['step_range']!=final_optimizers[name]['step_range']:
                raise RuntimeError('Frozen attribute Adam state advanced')
    save(out/'training.json',{'seconds':sum(iteration_seconds),'training_wall_seconds':wall,
        'timing_note':'seconds sums native train_iteration calls; wall includes callbacks, logging and checkpoint saving.',
        'trainable_parameters':sum(p.numel() for p in model.gauss_params.values() if p.requires_grad),
        'peak_cuda_bytes':torch.cuda.max_memory_allocated(),'log':log,'spec':spec,'variant':variant,
        'start_step':30000,'final_step':trainer.step,'total_gaussians':len(model.means),
        'geometry_before':before,'geometry_after':after,'rebound_optimizer_groups':rebound,
        'initial_renderer_parity_max':parity,'fixed_training_background':fixed_background,
        'initial_optimizers':initial_optimizers,'final_optimizers':final_optimizers,
        'restarted_active_adam':restarted,'cuda_device':torch.cuda.get_device_name(),
        'active_attributes':groups,'active_parameter_names':active,
        'parameter_hashes_before':parameter_before,'parameter_hashes_after':parameter_after,
        'checkpoint':str(trainer.checkpoint_dir/f'step-{expected:09d}.ckpt'),
        'deployment_model_note':'Native Splatfacto continuation; active Adam state is restarted only when explicitly specified. Frozen optimizer and scheduler states are retained.'})
    evaluated=copy.deepcopy(spec);evaluated['evaluation_step']=expected;evaluated['continuation_steps']=spec['steps']
    for split in ['val','test']:
        evaluate(pipeline,model,renderer,None,out,evaluated,split,reference_renderer=reference)
    del trainer;gc.collect();torch.cuda.empty_cache()


def run_control(spec,out,variant):
    if spec['variants'][variant]['bank']=='native_stock':stock_control(spec,out,variant)
    elif spec['variants'][variant]['bank']=='native_sh':appearance_control(spec,out)
    elif spec['variants'][variant]['bank']=='attribute_swap':attribute_swap_control(spec,out,variant)
    else:raise ValueError(variant)
