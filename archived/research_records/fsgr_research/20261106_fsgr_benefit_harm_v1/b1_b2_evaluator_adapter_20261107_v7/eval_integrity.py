"""Narrow prospective eval-state and camera digests, not complete sandboxing."""
import hashlib
import torch

def digest(value):
    h=hashlib.sha256()
    def add(v):
        if isinstance(v,torch.Tensor):
            if v.is_sparse or v.is_meta:raise RuntimeError('unsupported tensor in eval digest')
            x=v.detach().cpu().contiguous();h.update(str((str(x.dtype),tuple(x.shape))).encode());h.update(x.reshape(-1).view(torch.uint8).numpy().tobytes())
        elif isinstance(v,dict):
            h.update(b'dict')
            for k in sorted(v,key=repr):add(k);add(v[k])
        elif isinstance(v,(list,tuple)):
            h.update(type(v).__name__.encode())
            for item in v:add(item)
        elif v is None or type(v) in (bool,int,float,str):h.update(repr(v).encode())
        else:raise RuntimeError('unsupported digest value: '+type(v).__name__)
        h.update(b'\0')
    add(value);return h.hexdigest()

def state(pipeline):
    model=pipeline.model
    return digest({'tensors':pipeline.state_dict(), 'grads':{name:p.grad for name,p in pipeline.named_parameters()},
                   'training':{name:m.training for name,m in pipeline.named_modules()},
                   'step':getattr(model,'step',None)})

def camera(camera):
    fields=('camera_to_worlds','fx','fy','cx','cy','height','width','camera_type','distortion_params','metadata')
    if any(not hasattr(camera,name) for name in fields):raise RuntimeError('camera digest fields missing')
    return digest({name:getattr(camera,name) for name in fields})
