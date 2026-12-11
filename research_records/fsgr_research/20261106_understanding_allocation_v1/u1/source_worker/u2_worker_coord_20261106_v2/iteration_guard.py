"""Per-iteration precheck binding for paused U2 candidate; no training entry."""
import contextlib
from integrated_driver import guarded_recording, sha

@contextlib.contextmanager
def bind_precheck(trainer,check_boundary,*,callback_type,before_location):
    """Append after all existing callbacks, fail if callback order mutates."""
    if not callable(check_boundary):raise ValueError('boundary check required')
    import nerfstudio.engine.callbacks as callbacks_module
    if (sha(callbacks_module.__file__)!='01652982518e383359450f43a1f20cef85e5e33d70b0ef94562b5b5ce5b121d2' or
        callback_type is not callbacks_module.TrainingCallback or
        before_location is not callbacks_module.TrainingCallbackLocation.BEFORE_TRAIN_ITERATION):
        raise RuntimeError('unverified BEFORE callback source/type')
    model=trainer.pipeline.model;callbacks=trainer.callbacks
    if not isinstance(callbacks,list):raise RuntimeError('trainer callback inventory unavailable')
    existing=list(callbacks); matches=[]
    for cb in existing:
        fn=cb.func
        if getattr(fn,'__self__',None) is model and getattr(fn,'__func__',None) is getattr(model.step_cb,'__func__',None):matches.append(cb)
    if len(matches)!=1:raise RuntimeError('expected exactly one model step callback')
    stepcb=matches[0]
    if stepcb.where_to_run!=[before_location] or stepcb.iters is not None or stepcb.update_every_num_iters not in (None,1):
        raise RuntimeError('model step callback schedule invalid')
    last={'step':None}
    def verify(step):
        expected=existing+[guard]
        if len(callbacks)!=len(expected) or any(a is not b for a,b in zip(callbacks,expected)):
            raise RuntimeError('callback ordering changed during guarded scope')
        if type(step) is not int or step<0 or model.step!=step or (last['step'] is not None and step<=last['step']):
            raise RuntimeError('stale, duplicate or invalid iteration boundary')
        check_boundary();last['step']=step
    guard=callback_type([before_location],verify)
    callbacks.append(guard)
    try:yield {'check_callback':guard,'initial_check':'performed by guarded_recording before callback bind'}
    finally:
        expected=existing+[guard]
        intact=len(callbacks)==len(expected) and all(a is b for a,b in zip(callbacks,expected))
        if guard in callbacks:callbacks.remove(guard)
        if not intact:raise RuntimeError('callback ordering changed during guarded scope')

@contextlib.contextmanager
def automatic_guarded_recording(candidate,trainer,*,task_dir,owner_sha256,slurm_id,callback_type,before_location):
    """Initial boundary check, then final BEFORE callback; does not train."""
    with guarded_recording(candidate,trainer,task_dir=task_dir,owner_sha256=owner_sha256,slurm_id=slurm_id) as handle:
        with bind_precheck(trainer,handle['pre_step_check'],callback_type=callback_type,before_location=before_location) as precheck:
            yield dict(handle,precheck=precheck)
