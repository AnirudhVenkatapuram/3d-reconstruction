"""Versioned U2 population safeguard. Not connected to trainer or launch."""
import contextlib,re
import torch

LIMIT=5_000_000
_TASK=re.compile(r'^U2-t0[24]-(?:42|43)-[01]-(?:N|Z|S|F|R|A|T|FA)$')

class ResourceAbort(RuntimeError):
    def __init__(self,record):
        super().__init__('U2 Gaussian population resource abort')
        self.record=record

def _abort(task_id,step,operation,before,selected,projected,sink):
    record=dict(task_id=task_id,step=step,operation=operation,before=before,selected=selected,
                projected=projected,limit=LIMIT,status='RESOURCE_ABORT',reason='population resource safeguard',algorithmic_point_cap=False)
    # Marker sink must succeed; any failure is explicit, not a successful abort.
    sink(record)
    raise ResourceAbort(record)

def check_population(params,*,task_id,step,sink):
    if not isinstance(task_id,str) or not _TASK.fullmatch(task_id) or type(step) is not int or step<0 or not callable(sink):raise ValueError('invalid task/step/sink')
    if 'means' not in params:raise ValueError('missing Gaussian means')
    before=len(params['means'])
    if before>LIMIT:_abort(task_id,step,'pre_step',before,0,before,sink)
    return before

@contextlib.contextmanager
def resource_scope(ops_module,default_module,model,*,task_id,sink):
    """Guard keyword-only default/feature strategy ops for one process scope.

    The original two-child split adds one per selected parent. Module alias or
    operation behavior differences fail closed. The caller must also invoke
    check_population before training and at each iteration boundary.
    """
    if not isinstance(task_id,str) or not _TASK.fullmatch(task_id) or not callable(sink):raise ValueError('invalid task/sink')
    originals={}
    for name in ('duplicate','split','remove'):
        a=getattr(ops_module,name,None);b=getattr(default_module,name,None)
        if not callable(a) or a is not b or getattr(a,'_u2_resource_guard',False):raise RuntimeError('unexpected/nested gsplat operation binding')
        originals[name]=a
    def make(name,original):
        def guarded(*args,**kwargs):
            if args:raise RuntimeError('positional gsplat operation arguments not audited')
            params=kwargs.get('params');mask=kwargs.get('mask');step=getattr(model,'step',None)
            if not isinstance(params,dict) and not hasattr(params,'keys'):raise RuntimeError('missing parameter dictionary')
            before=check_population(params,task_id=task_id,step=step,sink=sink)
            if not isinstance(mask,torch.Tensor) or mask.dtype!=torch.bool or mask.ndim!=1 or len(mask)!=before:raise RuntimeError('invalid operation mask')
            selected=int(mask.sum().item())
            after=before+(selected if name in ('duplicate','split') else -selected)
            if after<0:raise RuntimeError('invalid projected population')
            if after>LIMIT:_abort(task_id,step,name,before,selected,after,sink)
            value=original(**kwargs)
            if len(params['means'])!=after:raise RuntimeError('gsplat population semantics mismatch after operation')
            return value
        guarded._u2_resource_guard=True
        return guarded
    wrappers={name:make(name,original) for name,original in originals.items()}
    for name,wrapper in wrappers.items():setattr(ops_module,name,wrapper);setattr(default_module,name,wrapper)
    try:yield
    finally:
        for name,original in originals.items():setattr(ops_module,name,original);setattr(default_module,name,original)
