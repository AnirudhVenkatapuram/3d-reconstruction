"""Run an immutable, fresh native-recipe geometric-prior control."""
import argparse
import hashlib
import json
from pathlib import Path
import runpy
import sys


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run-dir',type=Path,required=True)
    p.add_argument('--arm',required=True)
    p.add_argument('--canary',action='store_true')
    args = p.parse_args()
    run = args.run_dir.resolve();spec=json.loads((run/'spec.json').read_text());source=run/'source'
    if args.arm not in spec['arms']:raise ValueError('Arm is not in the frozen experiment')
    for name,digest in spec['source_sha256'].items():
        if sha(source/name)!=digest:raise RuntimeError('Frozen source changed: '+name)
    pack=Path(spec['pack']);cache=Path(spec['geometry_cache_dir'])
    if sha(spec['reference_initialization'])!=spec['reference_initialization_sha256']:
        raise RuntimeError('Reference initialization metadata changed')
    if spec.get('discovery_decision_sha256') and sha(run/'FROZEN_DISCOVERY_DECISION.json')!=spec['discovery_decision_sha256']:
        raise RuntimeError('Frozen discovery decision changed')
    index=json.loads((cache/'index.json').read_text())
    if sha(pack/'transforms.json')!=spec['transforms_sha256'] or index['transforms_sha256']!=spec['transforms_sha256']:
        raise RuntimeError('Canonical pack changed')
    for entry in index['entries'].values():
        if sha(pack/entry['image'])!=entry['source_sha256']:raise RuntimeError('Teacher/training image mismatch')
    import copy
    import torch
    from nerfstudio.configs.method_configs import method_configs
    from nerfstudio.models.splatfacto import SplatfactoModel
    from fsgr.config import FsgrModelConfig
    from fsgr.model import FsgrModel

    native=method_configs['splatfacto']
    if args.arm!='stock_depth_output':
        config=FsgrModelConfig()
        for key,value in vars(native.pipeline.model).items():
            if key!='_target':setattr(config,key,copy.deepcopy(value))
        config.guidance_mode='depth';config.beta=0.;config.enable_perceptual_loss=False
        config.saliency_weighted_l1=False;config.densify_saliency_lambda=0.
        config.geometry_cache_dir=str(cache)
        setting=spec.get('depth_arm_config',{}).get(args.arm)
        config.depth_loss_weight=setting['weight'] if setting else {'depth_001':.001,'depth_01':.01}[args.arm]
        config.depth_gradient_mode=setting['gradient_mode'] if setting else 'coupled'
        config.depth_warmup_steps=1000;config.depth_ramp_steps=1000;config.depth_patch_size=32
        native.pipeline.model=config
    # This baseline controls the extra expected-depth render channel itself.
    native.pipeline.model.output_depth_during_training=True
    holder={};statistics=dict(active_steps=0,first_active_step=None,full_strength_seen=False,samples=[],gradient_route_audit=None)
    original_populate=SplatfactoModel.populate_modules
    def capture_model(self):
        original_populate(self);holder['model']=self
    SplatfactoModel.populate_modules=capture_model
    original_depth=FsgrModel._get_depth_loss_dict
    def check_depth(self,outputs,batch,metrics_dict=None):
        losses=original_depth(self,outputs,batch,metrics_dict)
        if 'depth_prior' in losses:
            if not losses['depth_prior'].requires_grad:raise RuntimeError('Depth loss detached')
            statistics['active_steps']+=1
            if statistics['first_active_step'] is None:statistics['first_active_step']=self.step
            strength=float(self._guidance_diagnostics['depth_strength'])
            if args.canary and statistics['gradient_route_audit'] is None and self.config.depth_gradient_mode!='coupled':
                names=['means','opacities','scales','quats']
                gradients=torch.autograd.grad(losses['depth_prior'],[self.gauss_params[key] for key in names],
                    retain_graph=True,allow_unused=True)
                audit={key:(None if gradient is None else float(gradient.norm())) for key,gradient in zip(names,gradients)}
                if not audit['means'] or not audit['opacities']:
                    raise RuntimeError('Depth gradients did not reach positions and opacity')
                if self.config.depth_gradient_mode=='separate_shape_frozen' and any(audit[key] is not None for key in ['scales','quats']):
                    raise RuntimeError('Depth gradients leaked into frozen Gaussian shapes')
                if self.config.depth_gradient_mode=='separate_all' and any(not audit[key] for key in ['scales','quats']):
                    raise RuntimeError('Separate-all control did not exercise shape gradients')
                if self.info['means2d'].grad is not None:
                    raise RuntimeError('Separate depth gradients contaminated native projected-mean density statistics')
                audit['native_projection_untouched']=True
                parity=float(self._guidance_diagnostics['depth_render_parity_max'])
                if parity>1e-4:raise RuntimeError('Separate and native expected-depth forward values differ')
                audit['depth_render_parity_max']=parity
                statistics['gradient_route_audit']=audit
            statistics['full_strength_seen']|=strength>=1
            if self.step in (1001,2000,2199,29999):
                statistics['samples'].append(dict(step=self.step,loss=float(losses['depth_prior']),
                    diagnostics={k:float(v) for k,v in self._guidance_diagnostics.items()}))
        return losses
    FsgrModel._get_depth_loss_dict=check_depth
    output=run/(('canary_' if args.canary else '')+args.arm)
    iterations=2200 if args.canary else 30000
    runner=source/'scripts/paper1_v2_run.py'
    sys.argv=[str(runner),'--pack',str(pack),'--output',str(output),'--renderer','splatfacto',
        '--track',spec['protocol'],'--pose-source','wriva','--seed',str(spec['training_seed']),'--iterations',str(iterations),
        '--execute','--skip-eval']
    runpy.run_path(str(runner),run_name='__main__')
    initialization=json.loads((output/'initialization.json').read_text())
    expected=json.loads(Path(spec['reference_initialization']).read_text())
    if initialization['seed']!=spec['training_seed'] or expected['seed']!=spec['training_seed']:
        raise RuntimeError('Requested initial training seed was not used')
    if initialization['parameters_sha256']!=expected['parameters_sha256']:
        raise RuntimeError('Native random initialization changed')
    model=holder['model']
    if not all(torch.isfinite(value).all() for value in model.gauss_params.values()):
        raise FloatingPointError('Nonfinite trained Gaussian parameter')
    if args.arm!='stock_depth_output' and (not statistics['active_steps'] or not statistics['full_strength_seen']):
        raise RuntimeError('Canary/training did not exercise the geometric prior fully')
    if args.arm!='stock_depth_output' and model._using_feature_strategy:
        raise RuntimeError('Depth control must retain native density control')
    info=dict(arm=args.arm,canary=args.canary,iterations=iterations,
        initial_parameters_identical_to_native=True,initial_count=initialization['count'],
        final_count=int(model.num_points),depth_statistics=statistics,
        teacher_targets_loaded=len(model._depth_cache.loaded) if args.arm!='stock_depth_output' else 0,
        geometry_cache_index_sha256=sha(cache/'index.json'),
        reporting_test_scored=False,reporting_test_evaluator_loaded=False,
        source_snapshot_sha256=spec['source_sha256'])
    (output/'control_audit.json').write_text(json.dumps(info,indent=2)+'\n')
    print('DEPTH_CONTROL_COMPLETE',args.arm,flush=True)


if __name__=='__main__':main()
