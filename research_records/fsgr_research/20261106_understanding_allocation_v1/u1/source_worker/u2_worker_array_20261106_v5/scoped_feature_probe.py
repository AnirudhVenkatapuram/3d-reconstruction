"""Single-device scoped probe with digest checks; CUDA unverified and release blocked."""
from contextlib import contextmanager
from feature_probe import inspect_cpu, Refused
import torch
from device_policy import validate_device
from state_transaction import probe_transaction

COMPONENTS=frozenset(('pipeline','optimizers','schedulers','scaler','strategy','camera_queue','camera_sampler','train_cameras','rng'))

def snapshot(trainer,primitive):
    components=primitive.component_digests(trainer)
    if not isinstance(components,dict) or set(components)!=COMPONENTS or any(not isinstance(v,str) or len(v)!=64 for v in components.values()):
        raise Refused('incomplete paired-state digest inventory')
    model=trainer.pipeline.model
    teacher=getattr(model,'_vggt',None)
    if teacher is None:raise Refused('teacher not loaded')
    params=list(model.parameters())
    if not params:raise Refused('empty model parameter inventory')
    device=validate_device(params[0].device)
    if any(p.device!=device for p in params):raise Refused('mixed model devices')
    seen=set()
    def capture(value):
        if isinstance(value,torch.Tensor):
            if value.device!=device:raise Refused('unexpected tensor device')
            storage=(str(value.device),value.untyped_storage().data_ptr())
            if value.numel() and storage in seen:raise Refused('unsupported tensor storage alias')
            if value.numel():seen.add(storage)
            return ('tensor',primitive.state_digest(value),value._version)
        if value is None or type(value) in (str,bool,int,float):return value
        if type(value) is dict:
            if not all(type(k) is str for k in value):raise Refused('unsupported info key')
            return tuple((k,capture(v)) for k,v in sorted(value.items()))
        if type(value) in (tuple,list):return (type(value).__name__,tuple(capture(v) for v in value))
        raise Refused('unsupported information object')
    grads=tuple((name,capture(p.grad)) for name,p in model.named_parameters())
    info=getattr(model,'info',None)
    if not isinstance(info,dict):raise Refused('renderer info unavailable')
    info_value=capture(info)
    projected=info.get('means2d')
    if not isinstance(projected,torch.Tensor):raise Refused('projected means unavailable')
    projected_grads=(capture(projected.grad),capture(getattr(projected,'absgrad',None)))
    buffers=tuple((name,capture(buffer)) for name,buffer in teacher.named_buffers())
    return (dict(components),tuple((name,m.training) for name,m in model.named_modules()),
            tuple((name,m.training) for name,m in teacher.named_modules()),grads,info_value,projected_grads,buffers)

class Probe:
    def __init__(self,route,trainer,primitive,adapter):
        self.route=route;self.trainer=trainer;self.primitive=primitive;self.adapter=adapter;self.used=False;self.result=None
    def observe(self,raw,applied,rgb,teacher):
        if self.used:raise Refused('feature probe is one-shot')
        self.used=True
        if teacher is not getattr(self.trainer.pipeline.model,'_vggt',None):raise Refused('teacher identity mismatch')
        before=snapshot(self.trainer,self.primitive)
        with probe_transaction(self.trainer,self.adapter,self.primitive):
            result=inspect_cpu(raw,applied,rgb,teacher,route='S' if self.route=='S' else 'F')
        after=snapshot(self.trainer,self.primitive)
        if before!=after:raise Refused('paired state or module mode changed during feature gradient probe')
        self.result={'gradient':result,'before':before,'after':after}

@contextmanager
def scoped_feature_probe(adapter,arm,trainer,primitive):
    if arm not in ('F','R','S','FA') or not getattr(adapter,'installed',False):raise Refused('installed feature adapter required')
    if adapter.trainer is not trainer or adapter.route != ('F' if arm=='FA' else arm) or adapter._u2_feature_probe is not None:
        raise Refused('trainer, feature arm or probe identity mismatch')
    probe=Probe(arm,trainer,primitive,adapter);adapter._u2_feature_probe=probe
    try:
        yield probe
        if not probe.used or probe.result is None:raise Refused('probe did not capture feature')
    finally:
        adapter._u2_feature_probe=None
        probe.trainer=None;probe.primitive=None;probe.adapter=None
