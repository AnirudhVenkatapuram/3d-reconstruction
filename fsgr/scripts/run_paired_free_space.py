#!/usr/bin/env python3
"""Fork native Gaussian training from a complete shared step1000 state.

Run prefix first, then each arm in separate processes on identical hardware.
The original immutable Paper1 worker constructs the native scientific recipe.
No reporting-test evaluator is invoked here.
"""
from pathlib import Path
import argparse
import copy
import hashlib
import json
import os
import runpy
import sys


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save_json(path, data):
    path.write_text(json.dumps(data, indent=2)+'\n')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir',type=Path,required=True)
    parser.add_argument('--phase',choices=['prefix','disabled','disabled_repeat','free_0001','free_001'],required=True)
    parser.add_argument('--final-step',type=int,default=29999)
    args=parser.parse_args(); run=args.run_dir.resolve()
    spec=json.loads((run/'spec.json').read_text()); source=run/'source'
    for name,digest in spec['source_sha256'].items():
        if sha(source/name)!=digest: raise RuntimeError(f'Frozen source changed: {name}')
    if args.final_step<1002: raise ValueError('Need at least two fork updates')
    import torch
    from nerfstudio.configs.method_configs import method_configs
    from nerfstudio.engine.trainer import Trainer
    from nerfstudio.engine.callbacks import TrainingCallbackLocation
    from nerfstudio.models.splatfacto import SplatfactoModel
    import nerfstudio.scripts.train as native_train
    from fsgr.config import FsgrModelConfig
    from fsgr.model import FsgrModel
    from fsgr.research import free_space
    from fsgr.research.controls import rebind_loaded_optimizer_parameters
    from fsgr.research.paired_state import (capture_sidecar, restore_sidecar, restore_rng,
        component_digests, state_digest)
    if torch.cuda.get_device_name()!='NVIDIA RTX A6000':
        raise RuntimeError('Paired cohort requires NVIDIA RTX A6000')
    pack=Path(spec['pack']); cache=Path(spec['geometry_cache_dir'])
    index=json.loads((cache/'index.json').read_text())
    if sha(pack/'transforms.json')!=index['transforms_sha256'] or index['confidence_policy']!='floor_filtered':
        raise RuntimeError('Teacher/pack mismatch')
    for entry in index['entries'].values():
        if sha(pack/entry['image'])!=entry['source_sha256']: raise RuntimeError('Teacher source pixels changed')
    native=method_configs['splatfacto']; config=FsgrModelConfig()
    for key,value in vars(native.pipeline.model).items():
        if key!='_target': setattr(config,key,copy.deepcopy(value))
    config.guidance_mode='free_space'; config.beta=0.; config.enable_perceptual_loss=False
    config.saliency_weighted_l1=False; config.densify_saliency_lambda=0.
    config.output_depth_during_training=False; config.geometry_cache_dir=str(cache)
    config.free_space_weight={'prefix':0.,'disabled':0.,'disabled_repeat':0.,'free_0001':.0001,'free_001':.001}[args.phase]
    config.free_space_samples=16; config.free_space_maximum_fraction=.25
    config.free_space_warmup_steps=1000; config.free_space_ramp_steps=1000
    config.free_space_freeze_shape=True; native.pipeline.model=config
    output=run/args.phase; prefix=run/'prefix'
    holder={}; first={}; stats=dict(active_steps=0, samples=[], maximum_raw_density=0.,full_strength_seen=False,sampler_rng_unchanged=True)
    original_outputs=FsgrModel.get_outputs
    def outputs(self,camera,*a,**kw):
        result=original_outputs(self,camera,*a,**kw)
        if self.step==1001:
            first['rgb']=state_digest(result['rgb'])
            first['camera']=state_digest(camera)
        return result
    FsgrModel.get_outputs=outputs
    original_sample=free_space.sample_free_space
    def sample(*a,**kw):
        cpu=torch.get_rng_state().clone(); gpu=torch.cuda.get_rng_state().clone()
        result=original_sample(*a,**kw)
        if not torch.equal(cpu,torch.get_rng_state()) or not torch.equal(gpu,torch.cuda.get_rng_state()):
            raise RuntimeError('Prior sampler changed native RNG')
        model=holder.get('trainer').pipeline.model if 'trainer' in holder else None
        if model is not None and model.step==1001: first['free_space_points']=state_digest(result)
        return result
    free_space.sample_free_space=sample
    original_loss=FsgrModel._get_free_space_loss_dict
    def loss(self,outputs,batch,metrics_dict=None):
        result=original_loss(self,outputs,batch,metrics_dict)
        if 'free_space_prior' in result:
            stats['active_steps']+=1
            stats['maximum_raw_density']=max(stats['maximum_raw_density'],float(self._guidance_diagnostics['free_space_raw']))
            stats['full_strength_seen'] |= float(self._guidance_diagnostics['free_space_strength'])>=1
            if self.step in [1001,1002,2000,2199,29999]:
                stats['samples'].append(dict(step=self.step,weighted_loss=float(result['free_space_prior']),
                    diagnostics={k:float(v) for k,v in self._guidance_diagnostics.items()}))
        return result
    FsgrModel._get_free_space_loss_dict=loss
    original_setup=Trainer.setup
    def setup(self,*a,**kw):
        original_setup(self,*a,**kw); holder['trainer']=self
        if args.phase=='prefix': return
        metadata=json.loads((prefix/'paired_prefix.json').read_text())
        if metadata['gpu']!=torch.cuda.get_device_name(): raise RuntimeError('Fork hardware mismatch')
        if sha(prefix/'sidecar.pt')!=metadata['sidecar_sha256'] or sha(metadata['checkpoint'])!=metadata['checkpoint_sha256']:
            raise RuntimeError('Shared prefix changed')
        sidecar=torch.load(prefix/'sidecar.pt',weights_only=False)
        changed=rebind_loaded_optimizer_parameters(self)
        restore_sidecar(self,sidecar)
        # RNG is restored last, after setup, rebinding, and all state checks.
        before=component_digests(self)
        for name,expected in metadata['component_digests'].items():
            if name!='rng' and before[name]!=expected: raise RuntimeError(f'Restored {name} mismatch')
        restore_rng(sidecar['rng'])
        restored=component_digests(self)
        if restored!=metadata['component_digests']: raise RuntimeError('Restored complete-state digest mismatch')
        holder['restored_components']=restored; holder['rebound_groups']=changed
        original_iteration=self.train_iteration
        def iteration(step):
            result=original_iteration(step)
            if step==1001:
                if first!=metadata['first_forward']: raise RuntimeError(f'First fork forward/sample mismatch: {first}')
                save_json(output/'first_forward_verified.json',dict(first_forward=first,
                    component_digests=restored,checkpoint_sha256=metadata['checkpoint_sha256'],
                    rebound_groups=changed,next_step=1001,first_forward_matches_prefix=True))
            return result
        self.train_iteration=iteration
    Trainer.setup=setup
    original_after=Trainer._after_train
    def after(self):
        original_after(self)
        if args.phase!='prefix': return
        if self.step!=1000 or self.pipeline.model.step!=1000: raise RuntimeError('Wrong prefix boundary')
        sidecar=capture_sidecar(self); digests=component_digests(self,sidecar)
        torch.save(sidecar,prefix/'sidecar.pt')
        checkpoint=self.checkpoint_dir/'step-000001000.ckpt'
        # Probe the NEXT native camera and forward without updating any parameter.
        # All fork processes restore the pre-probe sidecar, including all RNG.
        self.pipeline.train()
        for callback in self.callbacks:
            callback.run_callback_at_location(1001,location=TrainingCallbackLocation.BEFORE_TRAIN_ITERATION)
        with torch.autocast(device_type='cuda',enabled=self.mixed_precision):
            self.pipeline.get_train_loss_dict(step=1001)
        if set(first)!= {'rgb','camera','free_space_points'}: raise RuntimeError('Incomplete first-forward probe')
        save_json(prefix/'paired_prefix.json',dict(step=1000,next_step=1001,
            checkpoint=str(checkpoint),checkpoint_sha256=sha(checkpoint),sidecar_sha256=sha(prefix/'sidecar.pt'),
            component_digests=digests,first_forward=first,gpu=torch.cuda.get_device_name(),
            next_camera=sidecar['train_unseen_cameras'][0],reporting_test_scored=False,
            native_callback_boundary='after all step1000 callbacks and native final save'))
    Trainer._after_train=after
    original_main=native_train.main
    def main_config(config):
        if args.phase=='prefix': config.max_num_iterations=1001
        else:
            metadata=json.loads((prefix/'paired_prefix.json').read_text())
            config.load_checkpoint=Path(metadata['checkpoint']); config.load_dir=None
            config.load_scheduler=True; config.max_num_iterations=args.final_step-1000
        return original_main(config)
    native_train.main=main_config
    runner=source/'scripts/paper1_v2_run.py'
    sys.argv=[str(runner),'--pack',str(pack),'--output',str(output),'--renderer','splatfacto',
        '--track',spec['protocol'],'--pose-source','wriva','--seed',str(spec['training_seed']),
        '--iterations',str(1001 if args.phase=='prefix' else args.final_step+1),'--execute','--skip-eval']
    runpy.run_path(str(runner),run_name='__main__')
    trainer=holder['trainer']; model=trainer.pipeline.model
    initialization=json.loads((output/'initialization.json').read_text())
    reference_path=Path(spec['reference_initialization'])
    if sha(reference_path)!=spec['reference_initialization_sha256']:
        raise RuntimeError('Native initialization reference changed')
    reference=json.loads(reference_path.read_text())
    if initialization['parameters_sha256']!=reference['parameters_sha256']:
        raise RuntimeError('Original seeded initialization mismatch')
    if not all(torch.isfinite(v).all() for v in model.gauss_params.values()): raise RuntimeError('Nonfinite final Gaussians')
    if args.phase!='prefix' and not (output/'first_forward_verified.json').is_file(): raise RuntimeError('Missing fork verification')
    import gsplat.cuda._backend as cuda_backend
    binary=Path(cuda_backend._C.__file__)
    save_json(output/'paired_audit.json',dict(phase=args.phase,final_step=trainer.step,initial_step=0 if args.phase=='prefix' else 1001,
        final_count=int(model.num_points),stats=stats,reporting_test_scored=False,
        initial_parameters_identical_to_native=True,gsplat_binary=str(binary),gsplat_binary_sha256=sha(binary),
        depth_cache_index_sha256=sha(cache/'index.json'),training_only_teacher=True,
        restored_component_digests=holder.get('restored_components'),source_sha256=spec['source_sha256']))
    print('PAIRED_FREE_SPACE_COMPLETE',args.phase,flush=True)

if __name__=='__main__': main()
