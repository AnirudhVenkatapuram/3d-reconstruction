"""CPU-only, explicitly bounded probe-state transaction; not a full Python snapshot."""
import copy
from contextlib import contextmanager
import torch

class StateRefused(RuntimeError): pass

def _grad_capture(tensor):
    value=tensor.grad
    return value, None if value is None else value.detach().clone()

def _grad_restore(tensor,saved):
    original,value=saved
    if original is None:
        tensor.grad=None
    else:
        if tensor.grad is not original:tensor.grad=original
        if not torch.equal(original,value):original.copy_(value)

def _copy_plain(value,seen):
    if isinstance(value,torch.Tensor):
        if value.device.type!='cpu':raise StateRefused('CPU info tensor required')
        key=(str(value.device),value.untyped_storage().data_ptr())
        if value.numel() and key in seen:raise StateRefused('unsupported shared tensor storage')
        if value.numel():seen.add(key)
        return ('tensor',value,value.detach().clone())
    if value is None or type(value) in (int,float,bool,str):return ('scalar',value)
    if type(value) is dict:
        if not all(type(k) is str for k in value):raise StateRefused('unsupported info keys')
        return ('dict',value,{k:_copy_plain(v,seen) for k,v in value.items()})
    if type(value) in (list,tuple):return ('list' if type(value) is list else 'tuple',value,[_copy_plain(v,seen) for v in value])
    raise StateRefused('unsupported info value')

def _restore_plain(saved):
    kind=saved[0]
    if kind=='scalar':return saved[1]
    if kind=='tensor':
        _,original,value=saved
        with torch.no_grad():
            if not torch.equal(original,value):original.copy_(value)
        return original
    _,original,children=saved
    if kind=='dict':
        original.clear();original.update({k:_restore_plain(v) for k,v in children.items()});return original
    values=[_restore_plain(v) for v in children]
    if kind=='list':original[:]=values;return original
    return tuple(values)

@contextmanager
def probe_transaction(trainer,adapter,primitive):
    """Restore listed state in finally; any mutation makes the probe fail.

    Existing graph tensors are not copied into new parameter objects. CUDA and
    arbitrary Python/cache/hook state are deliberately unsupported.
    """
    model=trainer.pipeline.model;dm=trainer.pipeline.datamanager
    if any(p.device.type!='cpu' for p in model.parameters()):raise StateRefused('CPU transaction only')
    if not isinstance(model.info,dict) or not isinstance(trainer.callbacks,list):raise StateRefused('info/callback list required')
    projected=model.info.get('means2d')
    if not isinstance(projected,torch.Tensor) or projected.device.type!='cpu':raise StateRefused('CPU projected tensor required')
    if not hasattr(dm,'eval_unseen_cameras'):raise StateRefused('eval queue unavailable')
    # Restrict adapter.pending to the normal pre-loss state; do not copy live graphs.
    if adapter.pending is not None:raise StateRefused('adapter pending must be empty')
    baseline=primitive.component_digests(trainer)
    sidecar=primitive.capture_sidecar(trainer)
    pipeline=copy.deepcopy(trainer.pipeline.state_dict())
    optim={k:copy.deepcopy(v.state_dict()) for k,v in trainer.optimizers.optimizers.items()}
    sched={k:copy.deepcopy(v.state_dict()) for k,v in trainer.optimizers.schedulers.items()}
    scaler=copy.deepcopy(trainer.grad_scaler.state_dict())
    param_grads=[(p,_grad_capture(p)) for p in model.parameters()]
    projected_grad=_grad_capture(projected)
    absent=object(); abs_original=getattr(projected,'absgrad',absent)
    if abs_original is not absent and not isinstance(abs_original,torch.Tensor):raise StateRefused('unsupported absgrad')
    abs_copy=None if abs_original is absent else abs_original.detach().clone()
    info=_copy_plain(model.info,set())
    modules=[(m,m.training) for m in model.modules()]
    callbacks=trainer.callbacks; callback_items=list(callbacks)
    callback_functions=[(c,c.func) for c in callbacks]
    eval_queue=copy.deepcopy(dm.eval_unseen_cameras)
    trainer_step=trainer.step;model_step=model.step;start_step=trainer._start_step
    def extra():
        # Uses the frozen primitive; unsupported values fail closed.
        current_abs=getattr(projected,'absgrad',None)
        return (primitive.state_digest(model.info),
                tuple(primitive.state_digest(p.grad) for p,_ in param_grads),
                primitive.state_digest(projected.grad),primitive.state_digest(current_abs),
                primitive.state_digest(dm.eval_unseen_cameras),trainer.step,model.step,trainer._start_step,
                tuple(m.training for m,_ in modules),id(trainer.callbacks),
                tuple((id(c),id(c.func)) for c in trainer.callbacks),adapter.pending is None)
    extra_baseline=extra()
    try:
        yield
    finally:
        # Detect first; restore even if the probe raised or state comparison fails.
        changed=False
        try:changed=primitive.component_digests(trainer)!=baseline or extra()!=extra_baseline
        except Exception:changed=True
        try:
            if changed:
                trainer.pipeline.load_state_dict(pipeline)
                for k,v in optim.items():trainer.optimizers.optimizers[k].load_state_dict(v)
                for k,v in sched.items():trainer.optimizers.schedulers[k].load_state_dict(v)
                trainer.grad_scaler.load_state_dict(scaler)
            primitive.restore_sidecar(trainer,sidecar)
            dm.eval_unseen_cameras=eval_queue
            trainer.step=trainer_step;model.step=model_step;trainer._start_step=start_step
            primitive.restore_rng(sidecar['rng'])
            model.info=_restore_plain(info)
            for p,saved in param_grads:_grad_restore(p,saved)
            _grad_restore(projected,projected_grad)
            if abs_original is absent:
                if hasattr(projected,'absgrad'):del projected.absgrad
            else:
                projected.absgrad=abs_original
                if not torch.equal(abs_original,abs_copy):abs_original.copy_(abs_copy)
            for module,mode in modules:module.training=mode
            trainer.callbacks=callbacks;callbacks[:]=callback_items
            for callback,fn in callback_functions:callback.func=fn
            adapter.pending=None
            if primitive.component_digests(trainer)!=baseline or extra()!=extra_baseline:
                raise StateRefused('post-restore identity check failed')
        except Exception as exc:raise StateRefused('supported-state restoration failed') from exc
        if changed:raise StateRefused('tracked paired state changed during probe; restored and aborting')
