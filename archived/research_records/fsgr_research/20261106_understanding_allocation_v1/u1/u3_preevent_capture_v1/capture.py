"""Unreleased U3 pre-growth state capture. No training entrypoint."""
import copy, hashlib, json, os, types
from contextlib import contextmanager
from pathlib import Path
import torch

class CaptureError(RuntimeError): pass

def capture_pre_event(trainer, step, destination, paired):
    """Capture at _grow_gs entry after ADC accumulation and before mutation.

    `paired` must be the source-pinned paired_state module. Output is incomplete
    until its separate receipt exists. The caller owns source/device/accounting
    verification; this function cannot release or run a scientific task.
    """
    model=trainer.pipeline.model
    if type(step) is not int or trainer.step!=step or model.step!=step:
        raise CaptureError('wrong event step')
    info=model.info
    if not isinstance(info,dict) or 'means2d' not in info:
        raise CaptureError('missing renderer information')
    projected=info['means2d']; absolute=getattr(projected,'absgrad',None)
    if not isinstance(projected,torch.Tensor) or not isinstance(absolute,torch.Tensor):
        raise CaptureError('missing projected absolute gradient')
    if not bool(torch.isfinite(absolute).all()):raise CaptureError('nonfinite projected absolute gradient')
    # Retain only explicitly supported information types; never pickle unknown
    # backend objects or silently drop them. Detached tensors do not retain the
    # live autograd graph: future optimization must perform a fresh forward.
    def detach(value):
        if isinstance(value,torch.Tensor): return value.detach().cpu().clone()
        if value is None or isinstance(value,(bool,int,float,str)):return value
        if isinstance(value,dict):return {k:detach(v) for k,v in value.items()}
        if isinstance(value,(list,tuple)):
            data=[detach(v) for v in value]
            return tuple(data) if isinstance(value,tuple) else data
        raise CaptureError('unsupported renderer info: '+type(value).__name__)
    sidecar=paired.capture_sidecar(trainer)
    payload={'step':step,'pipeline':copy.deepcopy(trainer.pipeline.state_dict()),
      'optimizers':{k:copy.deepcopy(v.state_dict()) for k,v in trainer.optimizers.optimizers.items()},
      'schedulers':{k:copy.deepcopy(v.state_dict()) for k,v in trainer.optimizers.schedulers.items()},
      'scaler':copy.deepcopy(trainer.grad_scaler.state_dict()),'sidecar':sidecar,
      'renderer_info':detach(info),'means2d_grad':detach(projected.grad),
      'means2d_absgrad':detach(absolute),
      'parameter_grads':{name:detach(p.grad) for name,p in model.named_parameters()},
      'module_modes':{name:bool(m.training) for name,m in trainer.pipeline.named_modules()}}
    path=Path(destination)
    with path.open('xb') as f:
        torch.save(payload,f);f.flush();os.fsync(f.fileno())
    h=hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''):h.update(chunk)
    receipt={'step':step,'sha256':h.hexdigest(),'status':'CAPTURED_NOT_VERIFIED',
             'live_autograd_graph_preserved':False,'quality_result':False}
    with path.with_suffix(path.suffix+'.json').open('x') as f:
        json.dump(receipt,f,sort_keys=True,indent=2);f.write('\n');f.flush();os.fsync(f.fileno())
    return receipt

def install_capture(trainer, targets, output_dir, paired):
    """Install once; preserve original growth operation and reject duplicates."""
    strategy=trainer.pipeline.model.strategy
    if not targets or len(set(targets))!=len(targets):raise CaptureError('unique event targets required')
    target=set(targets); seen=set(); original=strategy._grow_gs
    had='_grow_gs' in vars(strategy); old=vars(strategy).get('_grow_gs')
    def wrapped(_strategy,*args,**kwargs):
        step=kwargs.get('step',args[3] if len(args)>3 else None)
        if step in target:
            if step in seen:raise CaptureError('duplicate event')
            capture_pre_event(trainer,step,Path(output_dir)/f'pre_event_{step}.pt',paired)
            seen.add(step)
        return original(*args,**kwargs)
    strategy._grow_gs=types.MethodType(wrapped,strategy)
    def uninstall():
        if had:strategy._grow_gs=old
        else:del strategy._grow_gs
        if seen!=target:raise CaptureError('missing prescribed event capture')
    return uninstall

@contextmanager
def capture_scope(trainer, targets, output_dir, paired):
    """Restore the method on every exit; preserve the original exception."""
    uninstall=install_capture(trainer,targets,output_dir,paired)
    try:
        yield
    except BaseException as error:
        try:uninstall()
        except Exception as cleanup_error:error.add_note('capture cleanup: '+str(cleanup_error))
        raise
    else:
        uninstall()
