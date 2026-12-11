"""Observe actual guarded ops, with no selection or topology modification."""
from contextlib import contextmanager
import torch
from composition import sha,OPS_SHA,DEFAULT_SHA

class ObservationRefused(RuntimeError):pass

@contextmanager
def observe_parents(model,event_step):
    import gsplat.strategy.ops as ops
    import gsplat.strategy.default as default
    if sha(ops.__file__)!=OPS_SHA or sha(default.__file__)!=DEFAULT_SHA:raise ObservationRefused('gsplat source pin mismatch')
    if model.step!=event_step:raise ObservationRefused('wrong observation step')
    initial=int(model.gauss_params['means'].shape[0]);records=[];original={}
    for name in ('duplicate','split'):
        a=getattr(ops,name);b=getattr(default,name)
        if a is not b:raise ObservationRefused('operation aliases differ')
        original[name]=a
    def make(name):
        def wrapped(*args,**kwargs):
            if args or kwargs.get('params') is not model.gauss_params:raise ObservationRefused('unexpected operation arguments')
            mask=kwargs.get('mask')
            if not isinstance(mask,torch.Tensor) or mask.dtype!=torch.bool or mask.ndim!=1:raise ObservationRefused('boolean parent mask required')
            if any(r['kind']==name for r in records) or (name=='duplicate' and records):raise ObservationRefused('operation order or multiplicity invalid')
            before=mask.detach().cpu().clone()
            result=original[name](*args,**kwargs)
            if not torch.equal(mask.detach().cpu(),before):raise ObservationRefused('operation mutated mask')
            records.append({'kind':name,'mask':before})
            return result
        return wrapped
    wrappers={name:make(name) for name in original}
    for name,wrapper in wrappers.items():setattr(ops,name,wrapper);setattr(default,name,wrapper)
    try:
        yield {'initial_population':initial,'operations':records,'_previous_aliases':original,'_observer_aliases':wrappers}
    finally:
        intact=all(getattr(ops,n) is wrappers[n] and getattr(default,n) is wrappers[n] for n in wrappers)
        for name,value in original.items():setattr(ops,name,value);setattr(default,name,value)
        if not intact:raise ObservationRefused('operation wrapper changed')

def canonical_masks(observation,growth_counts):
    """Validate actual event counts and map split's post-dup indices to old parents."""
    n=observation['initial_population'];ops=observation['operations']
    if type(n) is not int or n<0 or not isinstance(growth_counts,tuple) or len(growth_counts)!=2 or any(type(x) is not int or x<0 for x in growth_counts):raise ObservationRefused('invalid growth result')
    by={r['kind']:r['mask'] for r in ops};clone=by.get('duplicate',torch.zeros(n,dtype=torch.bool))
    if clone.numel()!=n or int(clone.sum())!=growth_counts[0]:raise ObservationRefused('duplicate mask/count mismatch')
    split=by.get('split',torch.zeros(n+growth_counts[0],dtype=torch.bool))
    if split.numel()!=n+growth_counts[0] or int(split.sum())!=growth_counts[1] or bool(split[n:].any()):raise ObservationRefused('split mask/count or child-slot mismatch')
    return {'clone':clone,'split':split[:n].clone()}

def compare_a_t(*args,**kwargs):
    raise ObservationRefused('actual common event-lineage provenance is not implemented; A/T comparison forbidden')
