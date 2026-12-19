"""Fail-closed 5M typed operation guard for recorded/replayed topology tapes."""
import re
import torch
LIMIT=5_000_000
_TASK=re.compile(r'^U3a-t0[24]-s(?:42|43)-(?:Z|A)-(?:off|on)-r[01]$')
class ResourceAbort(RuntimeError):
    def __init__(self,record):super().__init__('U3 replay population resource abort');self.record=record
class Guard:
    def __init__(self,model,task_id,sink):
        if not isinstance(task_id,str) or not _TASK.fullmatch(task_id) or not callable(sink):raise ValueError('invalid U3 replay task/sink')
        self.model=model;self.task_id=task_id;self.sink=sink
    def initial(self):
        n=len(self.model.gauss_params['means'])
        if n>LIMIT:self._abort('initial',self.model.step,n,0,n)
        return n
    def _abort(self,operation,step,before,selected,projected):
        r=dict(task_id=self.task_id,status='RESOURCE_ABORT',operation=operation,step=step,before=before,selected=selected,projected=projected,limit=LIMIT,algorithmic_point_cap=False)
        self.sink(r);raise ResourceAbort(r)
    def before(self,operation,params,mask,step):
        if operation not in ('duplicate','split','remove') or type(step) is not int or step<0 or self.model.step!=step:raise RuntimeError('unexpected replay operation or step')
        if 'means' not in params:raise RuntimeError('missing means')
        n=len(params['means'])
        if not isinstance(mask,torch.Tensor) or mask.dtype!=torch.bool or mask.ndim!=1 or len(mask)!=n:raise RuntimeError('invalid operation mask')
        selected=int(mask.sum().item());after=n+(selected if operation in ('duplicate','split') else -selected)
        if n>LIMIT or after>LIMIT:self._abort(operation,step,n,selected,after)
        if after<0:raise RuntimeError('invalid projected population')
        return after
    def after(self,operation,params,expected,step):
        if self.model.step!=step or len(params['means'])!=expected:raise RuntimeError('topology population or step mismatch')
