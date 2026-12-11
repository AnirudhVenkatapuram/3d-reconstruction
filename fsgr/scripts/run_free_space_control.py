"""Fresh native-RGB training with a matched disabled camera-ray density prior."""
from pathlib import Path
import argparse,copy,hashlib,json,runpy,sys


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    p=argparse.ArgumentParser();p.add_argument('--run-dir',type=Path,required=True)
    p.add_argument('--arm',choices=['disabled','free_0001','free_001'],required=True)
    p.add_argument('--canary',action='store_true');args=p.parse_args()
    run=args.run_dir.resolve();spec=json.loads((run/'spec.json').read_text());source=run/'source'
    for name,digest in spec['source_sha256'].items():
        if sha(source/name)!=digest:raise RuntimeError('Frozen free-space source changed')
    if sha(spec['reference_initialization'])!=spec['reference_initialization_sha256']:
        raise RuntimeError('Native initialization reference changed')
    pack=Path(spec['pack']);cache=Path(spec['geometry_cache_dir']);index=json.loads((cache/'index.json').read_text())
    if sha(pack/'transforms.json')!=index['transforms_sha256'] or index.get('confidence_policy')!='floor_filtered':
        raise RuntimeError('Free-space teacher must use the correct training-only floor-filtered pack')
    for entry in index['entries'].values():
        if sha(pack/entry['image'])!=entry['source_sha256']:raise RuntimeError('Teacher images changed')
    import torch
    from nerfstudio.configs.method_configs import method_configs
    from nerfstudio.models.splatfacto import SplatfactoModel
    from fsgr.config import FsgrModelConfig
    from fsgr.model import FsgrModel
    from fsgr.research import free_space
    native=method_configs['splatfacto'];config=FsgrModelConfig()
    for key,value in vars(native.pipeline.model).items():
        if key!='_target':setattr(config,key,copy.deepcopy(value))
    config.guidance_mode='free_space';config.beta=0.;config.enable_perceptual_loss=False
    config.saliency_weighted_l1=False;config.densify_saliency_lambda=0.
    config.output_depth_during_training=False;config.geometry_cache_dir=str(cache)
    config.free_space_weight={'disabled':0.,'free_0001':.0001,'free_001':.001}[args.arm]
    config.free_space_samples=16;config.free_space_maximum_fraction=.25
    config.free_space_warmup_steps=1000;config.free_space_ramp_steps=1000;config.free_space_freeze_shape=True
    native.pipeline.model=config
    holder={};stats=dict(active_steps=0,full_strength_seen=False,maximum_raw_density=0.,samples=[],gradient_route_audit=None,sampler_rng_unchanged=False)
    original_populate=SplatfactoModel.populate_modules
    def populate(self):original_populate(self);holder['model']=self
    SplatfactoModel.populate_modules=populate
    original_sample=free_space.sample_free_space
    def check_rng(*a,**kw):
        if stats['sampler_rng_unchanged']:return original_sample(*a,**kw)
        cpu=torch.get_rng_state().clone();gpu=torch.cuda.get_rng_state().clone();result=original_sample(*a,**kw)
        if not torch.equal(cpu,torch.get_rng_state()) or not torch.equal(gpu,torch.cuda.get_rng_state()):
            raise RuntimeError('Guide sampling perturbed native global RNG')
        stats['sampler_rng_unchanged']=True;return result
    free_space.sample_free_space=check_rng
    original_loss=FsgrModel._get_free_space_loss_dict
    def check_loss(self,outputs,batch,metrics_dict=None):
        result=original_loss(self,outputs,batch,metrics_dict)
        if 'free_space_prior' in result:
            if not result['free_space_prior'].requires_grad:raise RuntimeError('Free-space loss detached')
            stats['active_steps']+=1;raw=float(self._guidance_diagnostics['free_space_raw'])
            stats['maximum_raw_density']=max(stats['maximum_raw_density'],raw)
            stats['full_strength_seen'] |= float(self._guidance_diagnostics['free_space_strength'])>=1
            if args.canary and stats['gradient_route_audit'] is None and raw>1e-8 and config.free_space_weight>0:
                names=['means','opacities','scales','quats']
                gradients=torch.autograd.grad(result['free_space_prior'],[self.gauss_params[k] for k in names],retain_graph=True,allow_unused=True)
                audit={name:None if gradient is None else float(gradient.norm()) for name,gradient in zip(names,gradients)}
                if not audit['means'] or not audit['opacities'] or audit['scales'] is not None or audit['quats'] is not None:
                    raise RuntimeError('Free-space gradient route failed: '+str(audit))
                if self.info['means2d'].grad is not None:raise RuntimeError('World density prior contaminated native projected-mean statistics')
                audit['native_projection_untouched']=True;stats['gradient_route_audit']=audit
            if self.step in [1001,2000,2199,29999]:stats['samples'].append(dict(step=self.step,weighted_loss=float(result['free_space_prior']),diagnostics={k:float(v) for k,v in self._guidance_diagnostics.items()}))
        return result
    FsgrModel._get_free_space_loss_dict=check_loss
    output=run/(('canary_' if args.canary else '')+args.arm);iterations=2200 if args.canary else 30000
    runner=source/'scripts/paper1_v2_run.py'
    sys.argv=[str(runner),'--pack',str(pack),'--output',str(output),'--renderer','splatfacto',
        '--track',spec['protocol'],'--pose-source','wriva','--seed','42','--iterations',str(iterations),'--execute','--skip-eval']
    runpy.run_path(str(runner),run_name='__main__')
    initialization=json.loads((output/'initialization.json').read_text());reference=json.loads(Path(spec['reference_initialization']).read_text())
    if initialization['parameters_sha256']!=reference['parameters_sha256']:raise RuntimeError('Native initialization changed')
    model=holder['model']
    if not all(torch.isfinite(v).all() for v in model.gauss_params.values()):raise RuntimeError('Nonfinite Gaussian parameters')
    if stats['active_steps']<1000 or not stats['full_strength_seen'] or not stats['sampler_rng_unchanged'] or model._using_feature_strategy:
        raise RuntimeError('Free-space control was not exercised as specified')
    if args.canary and config.free_space_weight>0 and stats['gradient_route_audit'] is None:
        raise RuntimeError('Canary never exercised nonzero position/opacity guidance')
    audit=dict(arm=args.arm,canary=args.canary,iterations=iterations,weight=config.free_space_weight,
        initial_parameters_identical_to_native=True,initial_count=initialization['count'],final_count=int(model.num_points),statistics=stats,
        depth_cache_index_sha256=sha(cache/'index.json'),teacher_targets_loaded=len(model._depth_cache.loaded),
        training_only_teacher=True,reporting_test_scored=False,output_depth_during_training=False,source_sha256=spec['source_sha256'])
    (output/'control_audit.json').write_text(json.dumps(audit,indent=2)+'\n');print('FREE_SPACE_CONTROL_COMPLETE',args.arm,flush=True)


if __name__=='__main__':main()
