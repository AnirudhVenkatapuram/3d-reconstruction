"""Unreleased evaluation-only runtime checks; testable private scope."""
from contextlib import contextmanager
import types
import torch

EVAL_GUARD_READY=False

def verify_setup_config(config,*,expected_parser_class,expected_downscale):
    parser=config.pipeline.datamanager.dataparser
    if type(parser) is not expected_parser_class:raise RuntimeError('parser config class mismatch')
    if type(expected_downscale) is not int or expected_downscale<1 or parser.downscale_factor != expected_downscale:
        raise RuntimeError('explicit frozen downscale factor required')
    return {'downscale_factor':expected_downscale,'status':'CONFIG_ONLY_NOT_EXPOSURE_PROOF'}

@contextmanager
def _eval_only(pipeline,*,expected_model_class,expected_teacher_class,verified_teacher, state_digest, camera_digest, optimizers=()):
    """Caller verifies source identities and initializes/restores teacher first.

    Guards known call surfaces; not a sandbox. On any exception discard process.
    """
    model=pipeline.model
    if type(model) is not expected_model_class or model.training or pipeline.training:
        raise RuntimeError('exact eval model required')
    teacher=getattr(model,'_vggt',None)
    if expected_teacher_class is not None and teacher is None:raise RuntimeError('required restored teacher missing')
    if expected_teacher_class is None and teacher is not None:raise RuntimeError('unexpected teacher for native/disabled control')
    if teacher is not None:
        if type(teacher) is not expected_teacher_class or not callable(verified_teacher):raise RuntimeError('unverified teacher class')
        verified_teacher(teacher)
        if any(m.training for m in teacher.modules()) or any(p.requires_grad for p in teacher.parameters()):
            raise RuntimeError('teacher must be frozen and eval')
    if any(p.requires_grad for p in pipeline.parameters()):raise RuntimeError('evaluation parameters not frozen')
    if not callable(state_digest) or not callable(camera_digest):raise RuntimeError('state/camera audit required')
    baseline=state_digest()
    if not isinstance(baseline,str) or len(baseline)!=64:raise RuntimeError('invalid state digest')
    saved=[];hooks=[]
    def replace(obj,name,fn):
        if obj is None or not hasattr(obj,name):return
        had=name in vars(obj);old=vars(obj).get(name);saved.append((obj,name,had,old));setattr(obj,name,types.MethodType(fn,obj))
    def deny(_obj,*args,**kwargs):raise RuntimeError('evaluation guard forbids loss, teacher, camera or appearance fitting')
    def deny_forward(_module,_args):raise RuntimeError('evaluation guard forbids teacher forward')
    original_render=getattr(model,'get_outputs_for_camera',None)
    if not callable(original_render):raise RuntimeError('render method missing')
    def render(_model,camera,*args,**kwargs):
        if pipeline.training or _model.training or torch.is_grad_enabled():raise RuntimeError('render outside frozen eval/no-grad')
        prior=camera_digest(camera)
        if not isinstance(prior,str) or len(prior)!=64:raise RuntimeError('invalid camera digest')
        output=original_render(camera,*args,**kwargs)
        if camera_digest(camera)!=prior or state_digest()!=baseline:raise RuntimeError('render mutated camera or model state')
        return output
    try:
        for name in ('get_loss_dict','_render_perceptual_tokens','_render_residual_features','_maybe_load_vggt','_lookup_guide','_apply_bilateral_grid'):
            replace(model,name,deny)
        replace(getattr(model,'camera_optimizer',None),'apply_to_camera',deny)
        for optimizer in optimizers:replace(optimizer,'step',deny)
        if teacher is not None:
            for module in teacher.modules():hooks.append(module.register_forward_pre_hook(deny_forward))
        replace(model,'get_outputs_for_camera',render)
        with torch.no_grad():yield {'status':'GUARD_ACTIVE_NOT_A_RELEASE'}
        if pipeline.training or model.training or state_digest()!=baseline:raise RuntimeError('evaluation scope changed model state')
    finally:
        for hook in hooks:hook.remove()
        for obj,name,had,old in reversed(saved):
            if had:setattr(obj,name,old)
            elif name in vars(obj):delattr(obj,name)

def run(*args,**kwargs):
    if not EVAL_GUARD_READY:raise RuntimeError('NOT RELEASED: evaluation guard authority absent')
    raise RuntimeError('NOT RELEASED: no reviewed evaluation entry')
