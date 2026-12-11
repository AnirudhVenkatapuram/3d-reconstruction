"""Direct trainer observations at explicit boundaries; not a causal comparison."""
import hashlib
from pathlib import Path
import torch

class CollectionFailure(RuntimeError): pass

def load_state_primitives(expected_sha256):
    import fsgr.research.paired_state as source
    if not isinstance(expected_sha256,str) or len(expected_sha256)!=64:
        raise CollectionFailure('frozen state-source hash required')
    if hashlib.sha256(Path(source.__file__).read_bytes()).hexdigest()!=expected_sha256:
        raise CollectionFailure('state-source hash mismatch')
    return source

def capture_boundary(trainer, primitive, label, *, losses=None):
    """Read component/RNG hashes and currently attached grads/absgrad.

    Labels identify boundaries, not the ADC value inside its callback. Component
    hashes use the frozen paired-state sidecar primitive, including RNG/queues.
    """
    if label not in ('before_iteration','after_iteration','after_callbacks'):
        raise CollectionFailure('unsupported observation boundary')
    model=trainer.pipeline.model
    grads={}
    for name,p in model.named_parameters():
        if p.grad is not None:
            if not torch.isfinite(p.grad).all():raise CollectionFailure('nonfinite parameter gradient')
            grads[name]=primitive.state_digest(p.grad)
    info=getattr(model,'info',None)
    projected=info.get('means2d') if isinstance(info,dict) else None
    absgrad=getattr(projected,'absgrad',None) if projected is not None else None
    if absgrad is not None and (not isinstance(absgrad,torch.Tensor) or not torch.isfinite(absgrad).all()):
        raise CollectionFailure('invalid projected absgrad')
    output={'boundary':label,'components':primitive.component_digests(trainer),
            'parameter_gradients':grads,'means2d_absgrad':None if absgrad is None else primitive.state_digest(absgrad)}
    if losses is not None:
        if not isinstance(losses,tuple) or len(losses)!=3 or not isinstance(losses[1],dict):
            raise CollectionFailure('unexpected native iteration result')
        loss,loss_dict,_=losses
        if not isinstance(loss,torch.Tensor) or loss.numel()!=1 or not torch.isfinite(loss).all():
            raise CollectionFailure('invalid total loss')
        if not all(isinstance(v,torch.Tensor) and v.numel()==1 and bool(torch.isfinite(v).all()) for v in loss_dict.values()):
            raise CollectionFailure('invalid component loss')
        output['loss']=primitive.state_digest(loss)
        output['loss_dict']=primitive.state_digest(loss_dict)
    return output

from contextlib import contextmanager

@contextmanager
def capture_adc_consumption(trainer, step):
    """Intercept exact strategy entry, after route replacement, and restore method."""
    model=trainer.pipeline.model;strategy=model.strategy
    original=strategy.step_post_backward
    own=strategy.__dict__.get('step_post_backward',None)
    had_own='step_post_backward' in strategy.__dict__
    record={}
    def wrapped(*args,**kwargs):
        if record:raise CollectionFailure('duplicate ADC strategy call')
        if args or kwargs.get('step') != step or kwargs.get('info') is not model.info:
            raise CollectionFailure('unexpected ADC strategy arguments')
        projected=model.info.get('means2d') if isinstance(model.info,dict) else None
        value=getattr(projected,'absgrad',None)
        if not isinstance(value,torch.Tensor) or not torch.isfinite(value).all():
            raise CollectionFailure('ADC consumed absgrad unavailable')
        record['step']=step
        record['absgrad']=value.detach().cpu().clone()
        return original(*args,**kwargs)
    strategy.step_post_backward=wrapped
    try:
        yield record
        if not record:raise CollectionFailure('ADC strategy call not observed')
    finally:
        if had_own:strategy.step_post_backward=own
        else:del strategy.step_post_backward
