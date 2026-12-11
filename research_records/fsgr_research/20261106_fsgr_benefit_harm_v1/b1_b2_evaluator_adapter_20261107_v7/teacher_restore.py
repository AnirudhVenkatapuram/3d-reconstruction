"""Unreleased FSGR native-checkpoint restore candidate; trusted bytes only."""
import copy
import hashlib
import random
import numpy as np
import torch

RESTORE_IMPLEMENTATION_READY = False

def sha(path):
    h = hashlib.sha256()
    with open(path,'rb') as f:
        for data in iter(lambda:f.read(1024*1024),b''): h.update(data)
    return h.hexdigest()

def equal(a,b):
    if isinstance(a,torch.Tensor): return isinstance(b,torch.Tensor) and a.dtype==b.dtype and a.shape==b.shape and torch.equal(a.cpu(),b.cpu())
    if isinstance(a,np.ndarray): return isinstance(b,np.ndarray) and np.array_equal(a,b)
    if isinstance(a,dict): return isinstance(b,dict) and set(a)==set(b) and all(equal(a[k],b[k]) for k in a)
    if isinstance(a,(tuple,list)): return type(a) is type(b) and len(a)==len(b) and all(equal(x,y) for x,y in zip(a,b))
    return type(a) is type(b) and a==b

def _rng():
    return (random.getstate(), np.random.get_state(), torch.get_rng_state(), torch.cuda.get_rng_state_all() if torch.cuda.is_initialized() else None)

def _restore_rng(value):
    random.setstate(value[0]); np.random.set_state(value[1]); torch.set_rng_state(value[2])
    if value[3] is not None: torch.cuda.set_rng_state_all(value[3])

def _optimizer_state(trainer):
    return {'optimizers':{k:v.state_dict() for k,v in trainer.optimizers.optimizers.items()},
            'schedulers':{k:v.state_dict() for k,v in trainer.optimizers.schedulers.items()},
            'scalers':trainer.grad_scaler.state_dict()}

def _bindings(trainer):
    return {k:[[id(p) for p in g['params']] for g in v.param_groups] for k,v in trainer.optimizers.optimizers.items()}

def _restore_core(trainer, path, digest, native_load, attest_teacher):
    """Testable core; caller must ensure fixed trusted checkpoint and source locks."""
    if sha(path)!=digest: raise RuntimeError('checkpoint byte hash mismatch')
    saved=torch.load(path,map_location='cpu',weights_only=False)
    if set(saved)!={'step','pipeline','optimizers','schedulers','scalers'}: raise RuntimeError('native checkpoint schema mismatch')
    prefix='_model._vggt.'
    normalized={(k[7:] if k.startswith('module.') else k):v for k,v in saved['pipeline'].items()}
    if len(normalized)!=len(saved['pipeline']): raise RuntimeError('ambiguous pipeline keys')
    teacher_keys={k for k in normalized if k.startswith(prefix)}
    if not teacher_keys: raise RuntimeError('checkpoint contains no teacher; candidate only supports teacher-bearing checkpoints')
    model=trainer.pipeline.model
    if getattr(model,'_vggt',None) is not None: raise RuntimeError('teacher unexpectedly preloaded')
    if trainer.config.load_dir is None or trainer.config.load_checkpoint is not None or trainer.config.load_step != saved['step']:
        raise RuntimeError('native load configuration is not explicit')
    from pathlib import Path
    if Path(trainer.config.load_dir).resolve()/f"step-{saved['step']:09d}.ckpt" != Path(path).resolve(): raise RuntimeError('native load target mismatch')
    rng=_rng(); old_bindings=_bindings(trainer); old_opt=copy.deepcopy(_optimizer_state(trainer))
    try:
        teacher=model._maybe_load_vggt()
        if teacher is None or teacher is not model._vggt: raise RuntimeError('teacher initialization failed')
        attest_teacher(teacher)
        if teacher.training or any(p.requires_grad for p in teacher.parameters()): raise RuntimeError('teacher is not frozen/eval')
        initial=trainer.pipeline.state_dict()
        if {k for k in initial if k.startswith(prefix)} != teacher_keys: raise RuntimeError('teacher key mismatch')
        if any(not equal(initial[k],normalized[k]) for k in teacher_keys): raise RuntimeError('checkpoint teacher differs from pinned initialized teacher')
        if _bindings(trainer)!=old_bindings or not equal(_optimizer_state(trainer),old_opt): raise RuntimeError('teacher initialization changed optimizers or bindings')
    finally:
        _restore_rng(rng)
    if rng[3] is None and torch.cuda.is_initialized(): raise RuntimeError('teacher initialization unexpectedly initialized CUDA; RNG preservation unproven')
    if sha(path)!=digest: raise RuntimeError('checkpoint changed before native load')
    native_load(trainer)
    if sha(path)!=digest: raise RuntimeError('checkpoint changed during native load')
    if trainer._start_step != saved['step']+1 or _bindings(trainer)!=old_bindings: raise RuntimeError('resume step or optimizer bindings changed')
    actual=trainer.pipeline.state_dict()
    if not equal(actual,normalized): raise RuntimeError('pipeline tensor mismatch after native restore')
    if not equal(_optimizer_state(trainer),{k:saved[k] for k in ('optimizers','schedulers','scalers')}): raise RuntimeError('optimizer/scheduler/scaler restore mismatch')
    if not equal(_rng(),rng): raise RuntimeError('native restore changed random state')
    return {'step':saved['step'],'teacher_keys':len(teacher_keys),'checkpoint_sha256':digest,'status':'RESTORED_NEEDS_FULL_STATE_AUDIT'}

def restore(*args,**kwargs):
    if not RESTORE_IMPLEMENTATION_READY: raise RuntimeError('NOT RELEASED: no approved teacher/source/restore authority')
    raise RuntimeError('NOT RELEASED: no independently reviewed executable entry')
