"""B3 CPU construction/composition candidate; no execution or job release.

Actual runtime entry point is permanently blocked. Test fixtures may exercise
the underscored integration helpers only with fabricated trainers/data.
"""
from contextlib import ExitStack, contextmanager
from dataclasses import fields
import hashlib
import json
import math
import os
from pathlib import Path
import re
import torch

ROOT=Path(__file__).resolve().parent
BASE=ROOT.parent
B3_DRAFT=BASE/'b1_b3_child_spec_draft_20261107_v1/B3_CHILD_SPEC_DRAFT.json'
B2_BUILDER=BASE/'b1_b2_prepared_harness_20261107_v1/prepare_b2.py'
B2_BUILDER_SHA='5b28b8c7f73da2ef8419326bfa8338d729f859434230ce9263d36b94edf040c8'
READY=False
POLICY='full_frame_resize_bilinear_align_corners_false'
ARMS=('C00','C10','C01','C11','CS')


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _integer(x):
    if isinstance(x,torch.Tensor):
        if x.numel()!=1:raise ValueError('camera/batch dimension must be scalar')
        x=x.item()
    if type(x) is not int:raise ValueError('camera/batch dimension must be integer')
    return x


def check_frozen_locks(lock_path,expected_lock_sha,*,task_id):
    """Metadata preflight only; not authorization or proof of real geometry."""
    if not re.fullmatch(r'[0-9a-f]{64}',str(expected_lock_sha)) or sha(lock_path)!=expected_lock_sha:
        raise ValueError('missing or changed external B3 lock')
    lock=json.loads(Path(lock_path).read_text())
    if lock.get('phase')!='B3' or lock.get('status')!='FROZEN':raise ValueError('B3 lock is not frozen')
    for key in ('b1_pass','b2_complete_and_b3_open','cpu_correctness_prepared'):
        if lock.get(key) is not True:raise ValueError(f'{key} missing')
    if lock.get('task_id')!=task_id:raise ValueError('task identity differs')
    for key in ('source_hash','input_hash','child_spec_hash','geometry_hash','teacher_catalog_hash'):
        if not re.fullmatch(r'[0-9a-f]{64}',str(lock.get(key,''))):raise ValueError(f'{key} missing')
    return {'status':'METADATA_ONLY_NOT_RELEASED','release_authority':False}


def prepare_config(capture,seed,arm,context,*,constructor=None):
    """Construct only a hard-blocked B2 config as a B3 source candidate."""
    if os.environ.get('CUDA_VISIBLE_DEVICES')!='':raise RuntimeError('CUDA must be explicitly hidden')
    if capture not in ('t02','t04') or type(seed) is not int or seed not in (42,43) or arm not in ARMS or context not in ('aligned','shifted'):
        raise ValueError('unknown B3 identity')
    draft=json.loads(B3_DRAFT.read_text())
    if draft.get('status')!='DRAFT_NOT_FROZEN_NOT_RELEASED' or draft.get('release_authority') is not False:
        raise RuntimeError('B3 candidate draft status changed')
    task=f'B3_{capture}_s{seed}_r0_{arm}_{context}_splatfacto_vggt'
    matches=[r for r in draft['rows'] if r.get('task_id')==task]
    if len(matches)!=1 or any(matches[0].get(k) is not None for k in ('source_hash','input_hash','child_spec_hash')):
        raise RuntimeError('expected unique unreleased B3 draft row with null hashes')
    if sha(B2_BUILDER)!=B2_BUILDER_SHA:raise RuntimeError('B2 CPU constructor source changed')
    if constructor is None:
        import importlib.util
        spec=importlib.util.spec_from_file_location('pinned_b2_constructor',B2_BUILDER)
        module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
        constructor=module.prepare
    # CS has the same combined parameter objective as C11; route is assigned
    # independently after restore. No science choice follows from this mapping.
    source_arm='C11' if arm=='CS' else arm
    config,trainer_class,verifier,receipt=constructor(capture,seed,source_arm)
    if (config._target is not trainer_class or receipt.get('trainer_setup') is not False or
        receipt.get('restore_run') is not False or receipt.get('scientific_fit') is not False or
        receipt.get('hard_block_tests')!=['setup','train_iteration','train']):
        raise RuntimeError('B2 constructor is not explicitly hard blocked')
    if getattr(config.pipeline.model,'max_gaussians',None)!=0 or getattr(config.pipeline.model,'densify_saliency_lambda',None)!=0:
        raise RuntimeError('B2 base must be native map-off with no algorithmic cap')
    config.output_dir=ROOT/'NOT_RELEASED_OUTPUT'/task
    return config,trainer_class,verifier,{'task_id':task,'status':'CPU_PREPARED_NOT_RELEASED',
        'b2_base_arm':source_arm,'b3_route_arm':arm,'context':context,'trainer_setup':False,
        'b2_receipt':receipt,'release_authority':False}


def make_geometry_guard(model,ordered_stems,geometry):
    """Require previously audited full-frame camera records on every view.

    The external geometry receipt's truth is NOT established here; only its
    presence and agreement with live camera/batch/render values are checked.
    """
    if (geometry.get('status')!='FROZEN' or geometry.get('spatial_policy')!=POLICY or
        geometry.get('crop_policy')!='full_frame' or geometry.get('distortion_policy')!='already_undistorted' or
        set(geometry.get('views',{}))!=set(ordered_stems)):
        raise ValueError('missing frozen full-frame geometry contract')
    atol=geometry.get('intrinsics_atol')
    if type(atol) not in (int,float) or not math.isfinite(atol) or not 0<=atol<=1e-5:
        raise ValueError('invalid frozen camera tolerance')
    if len(set(ordered_stems))!=len(ordered_stems):raise ValueError('training stems are not unique')
    def guard(camera,outputs,batch):
        ci=_integer(getattr(camera,'metadata',{}).get('cam_idx'));bi=_integer(batch.get('image_idx'))
        if ci!=bi or not 0<=ci<len(ordered_stems):raise RuntimeError('camera/batch index differs')
        stem=ordered_stems[ci];record=geometry['views'][stem]
        if getattr(model,'_last_stem',None)!=stem:raise RuntimeError('camera/model fitting stem differs')
        h,w=_integer(camera.height),_integer(camera.width)
        if (h,w)!=(record.get('height'),record.get('width')):raise RuntimeError('camera/full-frame dimensions differ')
        image=batch.get('image');rgb=outputs.get('rgb')
        if not isinstance(image,torch.Tensor) or image.ndim!=3 or tuple(image.shape[:2])!=(h,w):
            raise RuntimeError('fitting image/full-frame geometry differs')
        if not isinstance(rgb,torch.Tensor) or rgb.ndim!=3 or rgb.shape[-1]!=3:
            raise RuntimeError('render geometry is invalid')
        if tuple(model._downscale_if_required(image).shape[:2])!=tuple(rgb.shape[:2]):
            raise RuntimeError('actual training image transform/render differs')
        if 'mask' in batch and tuple(model._downscale_if_required(batch['mask']).shape[:2])!=tuple(rgb.shape[:2]):
            raise RuntimeError('mask/render transform differs')
        K=camera.get_intrinsics_matrices()
        if not isinstance(K,torch.Tensor) or K.numel()!=9:raise RuntimeError('camera intrinsics shape differs')
        expected=torch.as_tensor(record.get('intrinsics'),device=K.device,dtype=K.dtype)
        if expected.shape!=(3,3) or not torch.isfinite(K).all() or not torch.isfinite(expected).all() or not torch.allclose(K.reshape(3,3),expected,atol=atol,rtol=0):
            raise RuntimeError('camera intrinsics differ')
        distortion=getattr(camera,'distortion_params',None)
        if distortion is not None and (not isinstance(distortion,torch.Tensor) or not torch.isfinite(distortion).all() or bool((distortion!=0).any())):
            raise RuntimeError('unsupported unverified lens distortion')
        if getattr(getattr(model.config,'camera_optimizer',None),'mode',None)!='off':
            raise RuntimeError('camera optimization must be off')
        return True
    return guard


def _install_feature_strategy(model,default_class,factory):
    """Convert a restored DefaultStrategy to the planned map-on policy."""
    old=model.strategy
    if type(old) is not default_class or getattr(model.config,'max_gaussians',0)!=0:
        raise RuntimeError('restored native strategy or zero algorithmic cap required')
    names={f.name for f in fields(default_class)}
    if set(vars(old))!=names:raise RuntimeError('unexpected mutable default strategy attributes')
    params={name:getattr(old,name) for name in names}
    strategy=factory(**params,saliency_lambda=.25,max_gaussians=0)
    if (type(strategy).__bases__!=(default_class,) or getattr(strategy,'saliency_lambda',None)!=.25 or
        getattr(strategy,'max_gaussians',None)!=0):raise RuntimeError('feature strategy construction differs')
    state=model.strategy_state
    if any(k in state and state[k] is not None for k in ('saliency_sum','saliency_count')):
        raise RuntimeError('restored strategy already has map accumulators')
    state['saliency_sum']=None;state['saliency_count']=None
    model.strategy=strategy
    return strategy


@contextmanager
def _compose_candidate(trainer,*,task_id,arm,condition,restored,geometry,ordered_stems,
                       catalog,cache_class,teacher_class,teacher_sources,binding,deps,sinks):
    """CPU fixture composition only; caller must discard trainer after exit."""
    if arm not in ARMS or condition not in ('aligned','shifted'):
        raise ValueError('invalid B3 route/context')
    rows=[r for r in json.loads(B3_DRAFT.read_text())['rows'] if r.get('task_id')==task_id]
    if (len(rows)!=1 or rows[0].get('arm')!=arm or rows[0].get('context')!=condition or
        catalog.get('scene')!=rows[0].get('scene') or geometry.get('capture')!=rows[0].get('scene')):
        raise RuntimeError('task, arm, context, catalog or geometry capture differs')
    if not isinstance(restored,dict) or any(restored.get(k) is not True for k in
          ('component_digests_verified','first_rgb_verified','first_photo_loss_verified')):
        raise RuntimeError('complete verified prefix restore receipt required')
    prefix=rows[0]['prefix_metadata']
    if (restored.get('metadata_sha256')!=prefix['metadata_sha256'] or
        restored.get('checkpoint_sha256')!=prefix['checkpoint_sha256_recorded'] or
        restored.get('sidecar_sha256')!=prefix['sidecar_sha256_recorded']):
        raise RuntimeError('restored prefix hashes differ from planned task')
    if (catalog.get('new_input_bytes_rehashed') is not True or
        not re.fullmatch(r'\d+',str(catalog.get('byte_rehash_job_id',''))) or
        not re.fullmatch(r'[0-9a-f]{64}',str(catalog.get('byte_rehash_source_catalog_sha256','')))):
        raise RuntimeError('teacher/input catalog lacks byte-audit provenance')
    if not all(callable(sinks.get(k)) for k in ('abort','event','cleanup')):
        raise ValueError('durable resource event/abort/cleanup sinks required')
    model=trainer.pipeline.model
    geom=make_geometry_guard(model,ordered_stems,geometry)
    strategy=_install_feature_strategy(model,deps['default_class'],deps['feature_factory'])
    strategy_guard=lambda m:(m.strategy is strategy and strategy.saliency_lambda==.25 and strategy.max_gaussians==0)
    method_names=('_maybe_load_vggt','_render_perceptual_tokens','get_loss_dict')
    failure=[None]
    def cleanup(label,fn):
        try:fn()
        except Exception as exc:
            if failure[0] is None:raise
            record={'task_id':task_id,'status':'CLEANUP_FAILURE','operation':label,
                    'error_type':type(exc).__name__,'error':str(exc)}
            failure[0].add_note(f'{label} cleanup failed: {type(exc).__name__}: {exc}')
            try:sinks['cleanup'](record)
            except Exception as sink_exc:
                failure[0].add_note(f'cleanup failure sink failed: {type(sink_exc).__name__}: {sink_exc}')
    try:
        with ExitStack() as stack:
            try:
                stack.enter_context(deps['bound_training_inputs'](trainer,catalog,expected_cache_class=cache_class,expected_teacher_class=teacher_class))
                old={name:(name in vars(model),vars(model).get(name)) for name in method_names}
                def restore_teacher():
                    for name,(had,value) in old.items():
                        if had:setattr(model,name,value)
                        elif name in vars(model):delattr(model,name)
                stack.callback(cleanup,'teacher_uninstall',restore_teacher)
                deps['teacher_guard'](trainer,arm,teacher_sources,rng_state=deps['rng_state'],
                                      restore_rng=deps['restore_rng'],state_digest=deps['state_digest'])
                map_state,unmap=deps['map_training'](model,binding,condition,deps['priority'],
                                                     geometry_guard=geom,strategy_guard=strategy_guard)
                stack.callback(cleanup,'unmap',unmap)
                stack.enter_context(deps['resource_guard'](trainer,task_id=task_id,
                                    abort_sink=sinks['abort'],event_sink=sinks['event']))
                adapter=deps['route_adapter'](trainer,arm,deps['after']).install()
                stack.callback(cleanup,'route_uninstall',adapter.uninstall)
                unguard=deps['map_adc_guard'](model,map_state,adapter)
                stack.callback(cleanup,'map_adc_uninstall',unguard)
                yield {'status':'CPU_FIXTURE_SCOPE_NOT_RELEASED','task_id':task_id,'map_state':map_state,
                       'route':adapter,'geometry_guard':geom,'strategy':strategy,'release_authority':False}
            except BaseException as exc:
                failure[0]=exc
                raise
    finally:
        # This candidate intentionally does not claim a trained/mutated trainer
        # can be rolled back. The parent must dispose of it after any scope.
        pass


def open_runtime_scope(*args,**kwargs):
    if not READY:raise RuntimeError('NOT RELEASED: B3 runtime provider and authoritative locks not integrated')
    raise RuntimeError('NOT RELEASED: create a separately reviewed runtime version')
