"""Fail-closed A donor shadow candidate for versioned topology recorder.

Mirrors frozen FeatureSteeredStrategy._grow_gs when max_gaussians == 0. This
code is unvalidated on GPU and must not be used to release U3.
"""
import contextlib,hashlib,math
from pathlib import Path
import torch

def file_sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()

@torch.no_grad()
def guided_growth_shadow(strategy,params,state,step):
    if getattr(strategy,'max_gaussians',None)!=0:raise RuntimeError('unsupported capped strategy')
    for key in ('means','scales'):
        if key not in params:raise RuntimeError('missing Gaussian parameter')
    for key in ('grad2d','count','scene_scale'):
        if key not in state or state[key] is None:raise RuntimeError('missing strategy state')
    grad=state['grad2d']; count=state['count'];n=len(params['means'])
    if grad.shape!=(n,) or count.shape!=(n,) or params['scales'].shape[0]!=n:raise RuntimeError('misaligned strategy state')
    if not torch.isfinite(grad).all() or not torch.isfinite(count).all() or not torch.isfinite(params['scales']).all() or (grad<0).any() or (count<0).any():raise RuntimeError('invalid strategy state')
    if not math.isfinite(float(state['scene_scale'])) or float(state['scene_scale'])<=0:raise RuntimeError('invalid scene scale')
    sal=state.get('saliency_sum');sal=torch.zeros_like(grad) if sal is None else sal
    sal_count=state.get('saliency_count');sal_count=count if sal_count is None else sal_count
    if sal.shape!=(n,) or sal_count.shape!=(n,) or not torch.isfinite(sal).all() or not torch.isfinite(sal_count).all() or (sal_count<0).any():raise RuntimeError('invalid saliency state')
    lam=float(strategy.saliency_lambda);threshold=float(strategy.grow_grad2d)
    if not math.isfinite(lam) or not math.isfinite(threshold) or lam<0 or threshold<=0:raise RuntimeError('invalid guidance threshold')
    mean=(sal/sal_count.clamp_min(1.)).clamp(0.,1.)
    thresh=torch.where(sal_count<=0,torch.full_like(mean,threshold),threshold/(1.+lam*mean))
    grads=grad/count.clamp_min(1)
    high=grads>thresh
    small=torch.exp(params['scales']).max(dim=-1).values<=strategy.grow_scale3d*state['scene_scale']
    duplicate=high&small;split=high&~small
    if step<strategy.refine_scale2d_stop_iter:
        if state.get('radii') is None or state['radii'].shape!=(n,) or not torch.isfinite(state['radii']).all():raise RuntimeError('missing screen radii')
        split |= state['radii']>strategy.grow_scale2d
    return dict(duplicate=duplicate.cpu().numpy(),split=split.cpu().numpy())

@contextlib.contextmanager
def guided_shadow_scope(tape_module,model,*,expected_module_sha256):
    """Patch only this versioned module; existing mask mismatch checks remain."""
    if file_sha(Path(tape_module.__file__))!=expected_module_sha256:raise RuntimeError('topology recorder source changed')
    original=tape_module.native_shadow;expected_strategy=model.strategy
    def checked(strategy,params,state,step,phase):
        if strategy is not expected_strategy:raise RuntimeError('unexpected strategy object')
        if phase=='grow':return guided_growth_shadow(strategy,params,state,step)
        if phase=='prune':return original(strategy,params,state,step,phase)
        raise RuntimeError('unknown topology phase')
    tape_module.native_shadow=checked
    try:yield
    finally:tape_module.native_shadow=original
