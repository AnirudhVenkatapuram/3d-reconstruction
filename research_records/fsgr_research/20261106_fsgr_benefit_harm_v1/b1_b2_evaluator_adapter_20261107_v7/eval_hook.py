"""Unreleased process-local evaluator hook, requires isolated one-thread process."""
from contextlib import contextmanager
from pathlib import Path
import torch
import teacher_restore as core

EVAL_HOOK_READY=False

@contextmanager
def _eval_hook(path,digest,expected_step,attest_teacher, *, expected_teacher):
    import nerfstudio.utils.eval_utils as ev
    original=ev.eval_load_checkpoint
    results=[]
    def intercept(config,pipeline):
        if results: raise RuntimeError('evaluator load invoked twice')
        if config.load_step != expected_step or Path(config.load_dir).resolve()/f'step-{expected_step:09d}.ckpt' != Path(path).resolve():
            raise RuntimeError('evaluation target/step mismatch')
        if core.sha(path)!=digest: raise RuntimeError('checkpoint hash mismatch')
        saved=torch.load(path,map_location='cpu',weights_only=False)
        if set(saved)!={'step','pipeline','optimizers','schedulers','scalers'} or saved['step']!=expected_step:
            raise RuntimeError('evaluation checkpoint schema/step mismatch')
        normalized={(k[7:] if k.startswith('module.') else k):v for k,v in saved['pipeline'].items()}
        if len(normalized)!=len(saved['pipeline']): raise RuntimeError('ambiguous pipeline keys')
        keys={k for k in normalized if k.startswith('_model._vggt.')}
        if bool(keys) != expected_teacher: raise RuntimeError('checkpoint teacher mode differs from arm')
        model=pipeline.model
        if getattr(model,'_vggt',None) is not None: raise RuntimeError('teacher unexpectedly preloaded')
        rng=core._rng()
        try:
            if keys:
                teacher=model._maybe_load_vggt()
                if teacher is None or teacher is not model._vggt: raise RuntimeError('teacher initialization failed')
                attest_teacher(teacher,model)
                if teacher.training or any(p.requires_grad for p in teacher.parameters()): raise RuntimeError('teacher is not frozen/eval')
                initial=pipeline.state_dict()
                if {k for k in initial if k.startswith('_model._vggt.')}!=keys: raise RuntimeError('teacher key mismatch')
                if any(not core.equal(initial[k],normalized[k]) for k in keys): raise RuntimeError('teacher tensor mismatch')
        finally: core._restore_rng(rng)
        if rng[3] is None and torch.cuda.is_initialized(): raise RuntimeError('unexpected CUDA initialization')
        if core.sha(path)!=digest: raise RuntimeError('checkpoint changed')
        actual_path,actual_step=original(config,pipeline)
        if Path(actual_path).resolve()!=Path(path).resolve() or actual_step!=expected_step or core.sha(path)!=digest:
            raise RuntimeError('evaluation native checkpoint identity changed')
        if not core.equal(pipeline.state_dict(),normalized) or not core.equal(core._rng(),rng):
            raise RuntimeError('evaluation restore tensor or RNG mismatch')
        results.append({'step':actual_step,'teacher_keys':len(keys),'status':'RESTORED_EVAL_UNVALIDATED'})
        return actual_path,actual_step
    ev.eval_load_checkpoint=intercept
    try:
        yield results
        if len(results)!=1: raise RuntimeError('evaluation checkpoint load not called exactly once')
    finally:
        ev.eval_load_checkpoint=original

def setup(*args,**kwargs):
    if not EVAL_HOOK_READY: raise RuntimeError('NOT RELEASED: evaluation authority absent')
    raise RuntimeError('NOT RELEASED: no reviewed executable evaluation entry')
