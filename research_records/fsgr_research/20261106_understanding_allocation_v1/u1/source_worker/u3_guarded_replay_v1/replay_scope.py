"""Versioned guarded U3 replay scope; no release or training entrypoint."""
import contextlib,hashlib,json,re
from pathlib import Path
import guarded_topology_replay as tape_module
import guard as guard_module
from guard import Guard
TAPE_SHA='8d8146f1374c95e9fb341c99cc84d7ed31ed5d6da1e0de371110a09dba1c6bbb'
GUARD_SHA='75a4faec32d7e5ff6633d4216025a9efbda62c24be933ec072ac26f40b1af165'
OPS_SHA='dd2d9b1c8ba5993115d23cc8d5e43153d03c4dcb5979297e2015eaae81b4828b'
DEFAULT_SHA='21e28f5c3782765a73388e5867078c0fc4f02f7f8eafd87c714f4535df8d8c63'
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def verify_snapshot(expected_snapshot_sha):
    root=Path(__file__).resolve().parent;pin=root/'SOURCE_PIN.json'
    if sha(pin)!=expected_snapshot_sha:raise RuntimeError('replay candidate source manifest changed')
    declared=json.loads(pin.read_text())
    if not isinstance(declared,dict) or set(declared)!={p.name for p in root.glob('*.py')}:raise RuntimeError('replay candidate source set changed')
    for name,digest in declared.items():
        if Path(name).name!=name or sha(root/name)!=digest:raise RuntimeError('replay candidate source changed: '+name)
    return declared

@contextlib.contextmanager
def replay_scope(model,*,task_id,reference_dir,expected_reference_sha,donor_receipt_path,expected_donor_receipt_sha,expected_snapshot_sha,output_dir,expected_strategy_class,abort_sink):
    verify_snapshot(expected_snapshot_sha)
    if type(model.strategy) is not expected_strategy_class:raise RuntimeError('unexpected replay strategy class')
    import gsplat.strategy.ops as ops
    import gsplat.strategy.default as default
    if sha(tape_module.__file__)!=TAPE_SHA or sha(guard_module.__file__)!=GUARD_SHA or sha(ops.__file__)!=OPS_SHA or sha(default.__file__)!=DEFAULT_SHA:
        raise RuntimeError('replay/backend source identity mismatch')
    match=re.fullmatch(r'U3a-(t0[24])-s(42|43)-(Z|A)-(?:off|on)-r[01]',task_id)
    if not match:raise ValueError('invalid U3 replay task identity')
    expected_donor=f'U2-{match.group(1)}-{match.group(2)}-0-{match.group(3)}'
    if sha(donor_receipt_path)!=expected_donor_receipt_sha:raise RuntimeError('donor receipt identity mismatch')
    donor=json.loads(Path(donor_receipt_path).read_text())
    if donor.get('task_id')!=expected_donor or donor.get('status')!='COMPLETE_VALID' or donor.get('tape_manifest_sha256')!=expected_reference_sha:
        raise RuntimeError('donor receipt does not bind prescribed repeat0 history')
    ref=Path(reference_dir);manifest=ref/'manifest.json'
    if sha(manifest)!=expected_reference_sha:raise RuntimeError('donor tape identity mismatch')
    data=json.loads(manifest.read_text())
    if data.get('mode')!='adaptive_record' or not data.get('phases') or data.get('exact_event_count_rng_checks') is not True:
        raise RuntimeError('invalid donor history manifest')
    guard=Guard(model,task_id,abort_sink);guard.initial()
    names=('duplicate','split','remove');originals={}
    for name in names:
        a=getattr(ops,name);b=getattr(default,name)
        if a is not b:raise RuntimeError('backend aliases already wrapped')
        originals[name]=(a,b)
    strategy=model.strategy
    methods={name:(name in vars(strategy),vars(strategy).get(name)) for name in ('_grow_gs','_prune_gs')}
    try:
        tape=tape_module.install_topology_tape(model,output_dir,ref,operation_guard=guard)
        wrappers={name:getattr(ops,name) for name in names}
        try:
            yield tape
            path=Path(output_dir)/'manifest.json'
            if not path.is_file():raise RuntimeError('missing completed replay receipt')
            result=json.loads(path.read_text())
            if result.get('mode')!='replay' or result.get('reference_sha256')!=expected_reference_sha:
                raise RuntimeError('invalid replay output receipt')
        finally:
            if any(getattr(ops,n) is not wrappers[n] or getattr(default,n) is not wrappers[n] for n in names):
                raise RuntimeError('topology wrapper aliases changed')
    finally:
        for name,(a,b) in originals.items():setattr(ops,name,a);setattr(default,name,b)
        for name,(had,value) in methods.items():
            if had:setattr(strategy,name,value)
            elif name in vars(strategy):delattr(strategy,name)

def launch(*args,**kwargs):raise RuntimeError('U3 is NOT_RELEASED')
