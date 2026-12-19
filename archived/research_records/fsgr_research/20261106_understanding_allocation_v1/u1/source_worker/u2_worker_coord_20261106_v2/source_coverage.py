"""Frozen actual strategy source checks; not proof of CUDA execution coverage."""
import inspect
from composition import sha,DEFAULT_SHA,OPS_SHA,TAPE_SHA

FEATURE_SHA='425487fc9f286037e04cfb843508717d91b711763f9b3aeb67d2020c935d047b'
PAIRED_STATE_SHA='e733bb8f134d1078953b3ef4a95577b8ac6e7857370f6d7ce714440e9b6ae6c0'
class CoverageRefused(RuntimeError):pass

def _check_instance_methods(strategy):
    if 'step_post_backward' in vars(strategy):raise CoverageRefused('unexpected instance callback override')
    cls=type(strategy)
    for name,phase in (('_grow_gs','grow'),('_prune_gs','prune')):
        if name not in vars(strategy):continue
        bound=vars(strategy)[name];fn=getattr(bound,'__func__',None)
        path=inspect.getsourcefile(fn) if fn is not None else None
        defaults=getattr(fn,'__defaults__',None)
        if (path is None or sha(path)!=TAPE_SHA or getattr(fn,'__name__',None)!='call' or
            not isinstance(defaults,tuple) or len(defaults)!=2 or defaults[0]!=phase or
            getattr(defaults[1],'__self__',None) is not strategy or
            getattr(defaults[1],'__func__',None) is not getattr(cls,name)):
            raise CoverageRefused('unverified instance topology wrapper')

def check_strategy(strategy):
    import gsplat.strategy.ops as ops
    import gsplat.strategy.default as default
    if sha(ops.__file__)!=OPS_SHA or sha(default.__file__)!=DEFAULT_SHA:raise CoverageRefused('gsplat source hash mismatch')
    cls=type(strategy)
    if cls is default.DefaultStrategy:
        _check_instance_methods(strategy)
        return 'native'
    source=inspect.getsourcefile(cls)
    if cls.__name__!='FeatureSteeredStrategy' or not issubclass(cls,default.DefaultStrategy) or source is None or sha(source)!=FEATURE_SHA:
        raise CoverageRefused('unknown strategy class or source')
    _check_instance_methods(strategy)
    if getattr(strategy,'max_gaussians',None)!=0:raise CoverageRefused('unexpected algorithmic point cap')
    return 'feature'
