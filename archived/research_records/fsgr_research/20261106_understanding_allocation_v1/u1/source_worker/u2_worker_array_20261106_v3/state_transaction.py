"""Single-device probe check: read only on success, discard on failure."""
from contextlib import contextmanager
import torch
from device_policy import validate_device,rng_snapshot

class StateRefused(RuntimeError): pass

def _snapshot(trainer,adapter,primitive):
    model=trainer.pipeline.model;dm=trainer.pipeline.datamanager
    if getattr(trainer,'_u2_probe_discarded',False):raise StateRefused('trainer task already discarded')
    params=list(model.parameters())
    if not params:raise StateRefused('model parameter inventory empty')
    device=validate_device(params[0].device)
    if any(p.device!=device for p in params):raise StateRefused('mixed model devices')
    if not isinstance(model.info,dict) or not isinstance(trainer.callbacks,list):raise StateRefused('info/callback list required')
    projected=model.info.get('means2d')
    if not isinstance(projected,torch.Tensor) or projected.device!=device:raise StateRefused('projected tensor must use model device')
    if not hasattr(dm,'eval_unseen_cameras') or adapter.pending is not None:raise StateRefused('missing eval queue or nonempty adapter pending')
    seen=set()
    def digest_value(v):
        if isinstance(v,torch.Tensor):
            if v.device!=device:raise StateRefused('unexpected tensor device')
            storage=(str(v.device),v.untyped_storage().data_ptr())
            if v.numel() and storage in seen:raise StateRefused('unsupported shared tensor storage')
            if v.numel():seen.add(storage)
            return ('tensor',id(v),v._version,primitive.state_digest(v))
        if v is None or type(v) in (str,bool,int,float):return v
        if type(v) is dict:
            if not all(type(k) is str for k in v):raise StateRefused('unsupported info key')
            return ('dict',id(v),tuple((k,digest_value(x)) for k,x in sorted(v.items())))
        if type(v) in (list,tuple):return (type(v).__name__,id(v),tuple(digest_value(x) for x in v))
        raise StateRefused('unsupported info value')
    info=digest_value(model.info)
    grads=tuple((id(p),digest_value(p.grad)) for p in model.parameters())
    projected_grads=(digest_value(projected.grad),digest_value(getattr(projected,'absgrad',None)))
    teacher=getattr(model,'_vggt',None)
    if teacher is None:raise StateRefused('teacher required')
    buffers=tuple((name,digest_value(value)) for name,value in teacher.named_buffers())
    modules=tuple((id(m),m.training) for m in model.modules())
    callbacks=(id(trainer.callbacks),tuple((id(c),id(c.func)) for c in trainer.callbacks))
    return (primitive.component_digests(trainer),primitive.state_digest(dm.eval_unseen_cameras),
            trainer.step,model.step,trainer._start_step,info,grads,projected_grads,buffers,modules,callbacks,rng_snapshot(device))

@contextmanager
def probe_transaction(trainer,adapter,primitive):
    """No writes on unchanged success. Failed tasks are discarded, never restored."""
    try:
        before=_snapshot(trainer,adapter,primitive)
        yield
        after=_snapshot(trainer,adapter,primitive)
        if before!=after:raise StateRefused('probe mutated tracked state; discard task')
    except BaseException:
        trainer._u2_probe_discarded=True
        raise
