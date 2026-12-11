"""Single-device same-graph feature-gradient candidate; CUDA unverified."""
import torch
from device_policy import validate_device, rng_snapshot

class Refused(RuntimeError): pass

def inspect_cpu(raw_feature, applied_feature, rgb, teacher, *, route):
    """No optimizer update; preserve graph, and check Python, NumPy, torch CPU/device RNG and teacher grads.

    Caller must supply two scalars from the same forward. This is an isolated
    primitive; it cannot establish trainer source, camera, graph, or release provenance.
    """
    if route not in ('F','S') or not isinstance(rgb,torch.Tensor) or not rgb.requires_grad:
        raise Refused('rendered RGB and supported route required')
    device=validate_device(rgb.device)
    if not isinstance(teacher,torch.nn.Module) or any(m.training for m in teacher.modules()):
        raise Refused('teacher and all children must be in eval mode')
    params=list(teacher.parameters())
    if any(p.requires_grad or p.device!=device for p in params):raise Refused('teacher parameters must be frozen')
    for scalar in (raw_feature,applied_feature):
        if not isinstance(scalar,torch.Tensor) or scalar.device!=device or scalar.numel()!=1 or not scalar.requires_grad or not bool(torch.isfinite(scalar).all()):
            raise Refused('finite live scalar required')
    before_rng=rng_snapshot(device)
    before_grads=[None if p.grad is None else p.grad.detach().clone() for p in params]
    try:
        raw=torch.autograd.grad(raw_feature,rgb,retain_graph=True,allow_unused=False)[0]
        applied=torch.autograd.grad(applied_feature,rgb,retain_graph=True,allow_unused=False)[0]
    except Exception as exc:
        raise Refused('feature graph does not reach rendered RGB') from exc
    finally:
        after_rng=rng_snapshot(device)
        if before_rng!=after_rng:
            raise Refused('gradient computation changed RNG; discard task')
    for p,before in zip(params,before_grads):
        if (before is None)!=(p.grad is None) or (before is not None and not torch.equal(before,p.grad)):
            raise Refused('teacher gradient changed')
    if not bool(torch.isfinite(raw).all()) or not bool(torch.isfinite(applied).all()) or not bool(torch.any(raw != 0)):
        raise Refused('raw feature gradient missing, zero or nonfinite')
    if route=='F' and not torch.equal(raw,applied):raise Refused('F applied gradient differs from raw')
    if route=='S' and bool(torch.any(applied != 0)):raise Refused('S applied gradient not zero')
    return {'raw':raw.detach().clone(),'applied':applied.detach().clone(),'route':route}

def run_live(*args,**kwargs):
    raise Refused('live trainer integration and correctness release unavailable')

class CpuOneShotLossHook:
    """Prototype around raw loss callable; not installed in actual trainer."""
    def __init__(self, original_loss, teacher, route):
        if not callable(original_loss) or route not in ('F','R','S','FA'):raise Refused('invalid hook configuration')
        self._loss=original_loss;self._teacher=teacher;self._route=route;self._used=False
    def __call__(self, outputs, batch, metrics_dict=None):
        if self._used:raise Refused('one-shot hook already consumed')
        self._used=True
        try:
            losses=self._loss(outputs,batch,metrics_dict)
            if not isinstance(losses,dict) or 'perceptual_vggt' not in losses or not isinstance(outputs,dict) or 'rgb' not in outputs:
                raise Refused('raw loss or rendered RGB missing')
            losses=dict(losses);raw=losses['perceptual_vggt']
            applied=raw*0.0 if self._route=='S' else raw
            result=inspect_cpu(raw,applied,outputs['rgb'],self._teacher,route='S' if self._route=='S' else 'F')
            losses['perceptual_vggt']=applied
            return losses,result
        finally:
            self._loss=None;self._teacher=None
