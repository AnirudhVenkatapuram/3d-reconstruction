"""Candidate non-teacher checkpoint payload; not integrated or released."""
from pathlib import Path
import hashlib,os,torch
TEACHER_PREFIXES=('_model._vggt.','module._model._vggt.')
def is_teacher(k):return any(k.startswith(x) for x in TEACHER_PREFIXES)
def payload(trainer,step,*,teacher_required):
 if int(step)!=step or step<0:raise ValueError('invalid step')
 pipeline=trainer.pipeline.module if hasattr(trainer.pipeline,'module') else trainer.pipeline
 state=pipeline.state_dict(); teacher=[k for k in state if is_teacher(k)]
 suspicious=[k for k in state if '._vggt.' in k and not is_teacher(k)]
 if suspicious:raise ValueError('unexpected teacher state path')
 if teacher_required and not teacher:raise ValueError('expected live teacher missing')
 if not teacher_required and teacher:raise ValueError('unexpected teacher in teacher-free arm')
 filtered={k:v for k,v in state.items() if not is_teacher(k)}
 if len(filtered)+len(teacher)!=len(state) or not filtered:raise ValueError('pipeline filtration invalid')
 return {'step':step,'pipeline':filtered,'optimizers':{k:v.state_dict() for k,v in trainer.optimizers.optimizers.items()},'schedulers':{k:v.state_dict() for k,v in trainer.optimizers.schedulers.items()},'scalers':trainer.grad_scaler.state_dict()},sorted(teacher)
def save_exclusive(trainer,step,path,*,teacher_required):
 data,excluded=payload(trainer,step,teacher_required=teacher_required)
 target=Path(path)
 with target.open('xb') as f:torch.save(data,f);f.flush();os.fsync(f.fileno())
 h=hashlib.sha256()
 with target.open('rb') as f:
  for b in iter(lambda:f.read(1<<20),b''):h.update(b)
 return {'path':str(target),'sha256':h.hexdigest(),'bytes':target.stat().st_size,'excluded_teacher_tensors':len(excluded),'excluded_keys':excluded}
