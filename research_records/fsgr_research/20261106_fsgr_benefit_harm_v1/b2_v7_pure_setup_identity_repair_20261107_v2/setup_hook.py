"""Unreleased scoped native setup pre-load hook; private test core only."""
from contextlib import contextmanager
from pathlib import Path
import types
import torch
import teacher_restore as core
import diagnostic_identity

HOOK_IMPLEMENTATION_READY = False

def _prefix_load(trainer, path, digest, expected_step, native_load):
    if core.sha(path)!=digest: raise RuntimeError('checkpoint byte hash mismatch')
    saved=torch.load(path,map_location='cpu',weights_only=False)
    if set(saved)!={'step','pipeline','optimizers','schedulers','scalers'} or saved['step']!=expected_step:
        raise RuntimeError('prefix schema or step mismatch')
    if expected_step!=1000: raise RuntimeError('training prefix must be step 1000')
    normalized={(k[7:] if k.startswith('module.') else k):v for k,v in saved['pipeline'].items()}
    if len(normalized)!=len(saved['pipeline']) or any(k.startswith('_model._vggt.') for k in normalized):
        raise RuntimeError('training prefix unexpectedly contains teacher')
    if getattr(trainer.pipeline.model,'_vggt',None) is not None: raise RuntimeError('training prefix model unexpectedly has teacher')
    if trainer.config.load_dir is None or trainer.config.load_checkpoint is not None or trainer.config.load_step!=expected_step:
        raise RuntimeError('native load configuration differs')
    if Path(trainer.config.load_dir).resolve()/f'step-{expected_step:09d}.ckpt' != Path(path).resolve(): raise RuntimeError('native load target differs')
    before_rng=core._rng(); before_bindings=core._bindings(trainer)
    native_load(trainer)
    if core.sha(path)!=digest or trainer._start_step!=expected_step+1: raise RuntimeError('prefix bytes or resume step differ')
    if before_bindings!=core._bindings(trainer) or not core.equal(before_rng,core._rng()): raise RuntimeError('prefix load changed bindings or RNG')
    if not core.equal(trainer.pipeline.state_dict(),normalized): raise RuntimeError('prefix pipeline mismatch')
    if not core.equal(core._optimizer_state(trainer),{k:saved[k] for k in ('optimizers','schedulers','scalers')}): raise RuntimeError('prefix optimizer state mismatch')
    return {'step':expected_step,'teacher_keys':0,'status':'PREFIX_RESTORED_NEEDS_SIDECAR_AUDIT'}

@contextmanager
def _hook(trainer, path, digest, expected_step, mode, attest_teacher):
    from nerfstudio.engine.trainer import Trainer
    if '_load_checkpoint' in vars(trainer): raise RuntimeError('trainer already overrides loader')
    cls=type(trainer)
    if cls.__name__=='B2DiagnosticTrainer': diagnostic_identity.active_target_descriptor(cls)
    elif cls.__name__=='NZDiagnosticTrainer': diagnostic_identity.nz_target_descriptor(cls)
    else: raise RuntimeError('exact source-pinned diagnostic trainer required')
    if mode not in ('training_prefix','teacher_checkpoint'): raise RuntimeError('invalid checkpoint mode')
    result=[]
    def intercept(this):
        if result: raise RuntimeError('native checkpoint load invoked twice')
        if mode=='training_prefix': value=_prefix_load(this,path,digest,expected_step,Trainer._load_checkpoint)
        else:
            if expected_step==1000: raise RuntimeError('teacher checkpoint cannot be training prefix')
            if core.sha(path)!=digest or torch.load(path,map_location='cpu',weights_only=False).get('step')!=expected_step: raise RuntimeError('teacher checkpoint hash or step differs')
            value=core._restore_core(this,path,digest,Trainer._load_checkpoint,attest_teacher)
            if value['step']!=expected_step: raise RuntimeError('teacher checkpoint step differs')
        result.append(value)
    trainer._load_checkpoint=types.MethodType(intercept,trainer)
    try:
        yield result
        if len(result)!=1: raise RuntimeError('native setup did not invoke hook exactly once')
    finally:
        del trainer._load_checkpoint

def setup(*args,**kwargs):
    if not HOOK_IMPLEMENTATION_READY: raise RuntimeError('NOT RELEASED: no hook authority')
    raise RuntimeError('NOT RELEASED: no reviewed setup entry')
