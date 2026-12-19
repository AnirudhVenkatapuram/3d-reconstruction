"""One B3 CPU config/strategy-construction audit; no trainer or GPU."""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace
import torch


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''):h.update(block)
    return h.hexdigest()


def load_pinned(path,expected,name):
    path=Path(path)
    if sha(path)!=expected:raise RuntimeError(f'{name}: source identity changed')
    spec=importlib.util.spec_from_file_location(name,path)
    module=importlib.util.module_from_spec(spec);sys.modules[name]=module;spec.loader.exec_module(module)
    return module


def inspect_candidate(config,receipt,*,capture,seed,arm,context,expected,inspector,driver,feature_factory,default_class,route_contract):
    issues=[];base='C11' if arm=='CS' else arm
    fields,base_issues=inspector.inspect_config(config,capture,seed,base,expected['b2_inspection'])
    issues.extend(base_issues)
    tid=f'B3_{capture}_s{seed}_r0_{arm}_{context}_splatfacto_vggt'
    if (receipt.get('task_id')!=tid or receipt.get('b2_base_arm')!=base or
        receipt.get('b3_route_arm')!=arm or receipt.get('context')!=context or
        receipt.get('trainer_setup') is not False or receipt.get('release_authority') is not False):
        issues.append('B3 task/base/route identity mismatch')
    m=config.pipeline.model
    # Mirror the pinned Splatfacto source's strategy config without creating a
    # model/trainer. num_train is a recorded split count, not a runtime dataset.
    train_count=expected['captures'][capture]['train_count']
    native=default_class(prune_opa=m.cull_alpha_thresh,grow_grad2d=m.densify_grad_thresh,
        grow_scale3d=m.densify_size_thresh,grow_scale2d=m.split_screen_size,
        prune_scale3d=m.cull_scale_thresh,prune_scale2d=m.cull_screen_size,
        refine_scale2d_stop_iter=m.stop_screen_size_at,refine_start_iter=m.warmup_length,
        refine_stop_iter=m.stop_split_at,reset_every=m.reset_alpha_every*m.refine_every,
        refine_every=m.refine_every,pause_refine_after_reset=train_count+m.refine_every,
        absgrad=m.use_absgrad,revised_opacity=False,verbose=True)
    standin=SimpleNamespace(strategy=native,config=m,strategy_state={})
    strategy=driver._install_feature_strategy(standin,default_class,feature_factory)
    if (type(strategy).__name__!='FeatureSteeredStrategy' or type(strategy).__bases__!=(default_class,) or
        strategy.saliency_lambda!=.25 or strategy.max_gaussians!=0 or not strategy.absgrad):
        issues.append('synthetic feature strategy settings differ')
    # Verify selector's same-state arithmetic with explicitly synthetic inputs.
    p=torch.tensor([[3.,4.],[100.,0.]])
    c=torch.tensor([[6.,8.],[1.,0.]])
    pa=torch.tensor([[5.,2.],[4.,8.]])
    ca=torch.tensor([[8.,9.],[1.,2.]])
    choice=route_contract.choose_route(arm,p,c,pa,ca,visible_mask=torch.tensor([True,False]))
    expected_adc=pa*2 if arm=='CS' else pa if arm in ('C00','C10') else ca
    if (choice.apply_feature_to_parameters!=(arm in ('C10','C11','CS')) or
        not torch.equal(choice.adc_absgrad,expected_adc) or
        (arm=='CS' and choice.magnitude_ratio!=2.)):
        issues.append('synthetic route selector or CS scalar differs')
    fields.update({'b3_context':context,'b3_arm':arm,'b2_base_arm':base,
        'b3_map_lambda_synthetic':strategy.saliency_lambda,
        'b3_strategy_target_synthetic':type(strategy).__module__+'.'+type(strategy).__name__,
        'b3_strategy_max_gaussians_synthetic':strategy.max_gaussians,
        'b3_strategy_pause_refine_synthetic':strategy.pause_refine_after_reset,
        'b3_route_feature_to_parameters_synthetic':choice.apply_feature_to_parameters,
        'b3_cs_magnitude_ratio_synthetic':choice.magnitude_ratio,
        'map_context_definition':expected['map_contexts'][context]})
    return fields,issues


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--spec',required=True);p.add_argument('--capture',choices=['t02','t04'],required=True)
    p.add_argument('--seed',type=int,choices=[42,43],required=True)
    p.add_argument('--arm',choices=['C00','C10','C01','C11','CS'],required=True)
    p.add_argument('--context',choices=['aligned','shifted'],required=True);a=p.parse_args()
    if os.environ.get('CUDA_VISIBLE_DEVICES')!='' or not os.environ.get('SLURM_JOB_ID'):
        raise RuntimeError('CPU Slurm allocation with CUDA hidden is required')
    if torch.cuda.is_available():raise RuntimeError('CUDA unexpectedly available')
    spec=json.loads(Path(a.spec).read_text())
    for name,item in spec['source_pins'].items():
        if sha(item['path'])!=item['sha256']:raise RuntimeError(f'{name}: pinned source changed')
    driver=load_pinned(**{'path':spec['source_pins']['b3_driver']['path'],
                         'expected':spec['source_pins']['b3_driver']['sha256'],'name':'b3_driver_pinned'})
    inspector=load_pinned(**{'path':spec['source_pins']['b2_inspector']['path'],
                            'expected':spec['source_pins']['b2_inspector']['sha256'],'name':'b2_inspector_pinned'})
    route=load_pinned(**{'path':spec['source_pins']['route_contract']['path'],
                        'expected':spec['source_pins']['route_contract']['sha256'],'name':'route_contract_pinned'})
    config,trainer,verifier,receipt=driver.prepare_config(a.capture,a.seed,a.arm,a.context)
    from fsgr.feature_steered_strategy import make_feature_steered_strategy
    from gsplat.strategy.default import DefaultStrategy
    import inspect
    feature_path=Path(inspect.getsourcefile(make_feature_steered_strategy)).resolve()
    if (not feature_path.is_relative_to(Path(spec['captures'][a.capture]['frozen_source_dir']).resolve()) or
        sha(feature_path)!=spec['feature_strategy_sha256']):
        raise RuntimeError('feature strategy source identity differs')
    fields,issues=inspect_candidate(config,receipt,capture=a.capture,seed=a.seed,arm=a.arm,context=a.context,
                                    expected=spec,inspector=inspector,driver=driver,
                                    feature_factory=make_feature_steered_strategy,default_class=DefaultStrategy,route_contract=route)
    if config._target is not trainer:issues.append('blocked trainer config target changed')
    result={'capture':a.capture,'seed':a.seed,'arm':a.arm,'context':a.context,
            'status':'PASS' if not issues else 'FAIL','issues':issues,'fields':fields,
            'source_receipt':receipt,'trainer_setup':False,'checkpoint_deserialization':False,
            'training':False,'gpu_used':False,'release_authority':False}
    print('B3_CONFIG_AUDIT_JSON='+json.dumps(result,sort_keys=True))
    if issues:raise SystemExit(1)


if __name__=='__main__':main()
