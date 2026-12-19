"""CPU-only prototype: U2 donor recorder + 5M guard scoped composition.

No runner, scheduler, release switch or permitted training entrypoint exists.
Record only: historical replay uses a separate direct wrapper call that can
bypass a module-level guard and is explicitly outside this scope.
"""
import contextlib,hashlib,json,re
from pathlib import Path
import frozen_topology_replay as tape_module
from guided_shadow import guided_shadow_scope
from resource_guard import check_population,resource_scope

TAPE_SHA='2d8f8f3fad910c237920e7451efe7d0ee2670edd2ebc9cb81f16b64c2f074a65'
OPS_SHA='dd2d9b1c8ba5993115d23cc8d5e43153d03c4dcb5979297e2015eaae81b4828b'
DEFAULT_SHA='21e28f5c3782765a73388e5867078c0fc4f02f7f8eafd87c714f4535df8d8c63'
TASK=re.compile(r'^U2-t0[24]-(?:42|43)-0-(Z|A)$')

def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()

@contextlib.contextmanager
def record_donor_with_guard(model,*,task_id,donor_tape_dir,expected_strategy_class,abort_sink):
    """Scope record-mode topology tape inside an outer fail-closed cap guard."""
    match=TASK.fullmatch(task_id) if isinstance(task_id,str) else None
    if not match or type(model.strategy) is not expected_strategy_class or not callable(abort_sink):
        raise ValueError('invalid repeat0 donor/strategy/abort sink')
    donor=match.group(1)
    import gsplat.strategy.ops as ops
    import gsplat.strategy.default as default
    if sha(tape_module.__file__)!=TAPE_SHA or sha(ops.__file__)!=OPS_SHA or sha(default.__file__)!=DEFAULT_SHA:
        raise RuntimeError('record/gsplat source changed')
    if donor=='A' and (getattr(model.strategy,'max_gaussians',None)!=0 or getattr(model.strategy,'saliency_lambda',None)!=.25):
        raise RuntimeError('guided donor strategy is not audited uncapped A')
    if donor=='Z' and hasattr(model.strategy,'saliency_lambda'):
        raise RuntimeError('Z donor must use native DefaultStrategy')
    check_population(model.gauss_params,task_id=task_id,step=model.step,sink=abort_sink)
    names=('duplicate','split','remove');originals={}
    for name in names:
        a=getattr(ops,name);b=getattr(default,name)
        if a is not b or getattr(a,'_u2_resource_guard',False):raise RuntimeError('operation aliases already wrapped')
        originals[name]=(a,b)
    strategy=model.strategy
    methods={name:(name in vars(strategy),vars(strategy).get(name)) for name in ('_grow_gs','_prune_gs')}
    guided=(guided_shadow_scope(tape_module,model,expected_module_sha256=TAPE_SHA) if donor=='A' else contextlib.nullcontext())
    try:
        with guided:
            tape=tape_module.install_topology_tape(model,donor_tape_dir,reference=None)
            with resource_scope(ops,default,model,task_id=task_id,sink=abort_sink):
                guards={name:getattr(ops,name) for name in names}
                try:
                    yield tape
                    manifest_path=Path(donor_tape_dir)/'manifest.json'
                    if not manifest_path.is_file():raise RuntimeError('recording finished without explicit tape receipt')
                    manifest=json.loads(manifest_path.read_text());phases=manifest.get('phases',[])
                    if manifest.get('mode')!='adaptive_record' or len(phases)<2 or len(phases)%2:
                        raise RuntimeError('recorded donor lacks complete grow/prune phases')
                    for i in range(0,len(phases),2):
                        grow,prune=phases[i:i+2]
                        if grow.get('phase')!='grow' or prune.get('phase')!='prune' or grow.get('step')!=prune.get('step') or grow.get('after')!=prune.get('before'):
                            raise RuntimeError('recorded grow/prune order is invalid')
                        if i and phases[i-1].get('after')!=grow.get('before'):
                            raise RuntimeError('recorded phase population discontinuity')
                    if sum(len(p.get('operations',[])) for p in phases)!=manifest.get('total_operations'):
                        raise RuntimeError('recorded operation count mismatch')
                finally:
                    if any(getattr(ops,n) is not guards[n] or getattr(default,n) is not guards[n] for n in names):
                        raise RuntimeError('guard aliases changed inside recording scope')
    finally:
        for name,(a,b) in originals.items():setattr(ops,name,a);setattr(default,name,b)
        for name,(had,value) in methods.items():
            if had:setattr(strategy,name,value)
            elif name in vars(strategy):delattr(strategy,name)

def launch(*args,**kwargs):raise RuntimeError('U2 donor composition is NOT_RELEASED')
