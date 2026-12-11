"""CPU task-ownership/identity receipt contracts; no scheduler submission."""
import hashlib,json,os,re
from pathlib import Path

_STATES={'READY','SUBMITTED','RUNNING','COMPLETE_VALID','INVALID_CORRECTNESS','RESOURCE_ABORT','INFRA_FAILURE','NOT_RUN_GATE_CLOSED'}
_TRANSITIONS={'READY':{'SUBMITTED','NOT_RUN_GATE_CLOSED'},'SUBMITTED':{'RUNNING','COMPLETE_VALID','INVALID_CORRECTNESS','RESOURCE_ABORT','INFRA_FAILURE'},'RUNNING':{'COMPLETE_VALID','INVALID_CORRECTNESS','RESOURCE_ABORT','INFRA_FAILURE'}}
_JOB=re.compile(r'^[0-9]+(?:_[0-9]+)?$')
_HEX=re.compile(r'^[0-9a-f]{64}$')
_ID=re.compile(r'^U2-t0[24]-(?:42|43)-[01]-(?:N|Z|S|F|R|A|T|FA)$')

def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''):h.update(chunk)
    return h.hexdigest()

def validate_lock(lock):
    if not isinstance(lock,dict) or set(lock)!={'sources','inputs'}:raise ValueError('source and input hash tables required')
    for section in ('sources','inputs'):
        table=lock[section]
        if not isinstance(table,dict) or not table:raise ValueError('empty hash table')
        for name,digest in table.items():
            if not isinstance(name,str) or not Path(name).is_absolute() or not isinstance(digest,str) or not _HEX.fullmatch(digest):raise ValueError('invalid pinned path or hash')
            if sha(name)!=digest:raise RuntimeError('locked file changed: '+name)
    return True

def _exclusive_json(path,value):
    raw=(json.dumps(value,sort_keys=True,indent=2)+'\n').encode()
    fd=os.open(path,os.O_WRONLY|os.O_CREAT|os.O_EXCL,0o600)
    try:
        with os.fdopen(fd,'wb') as stream:stream.write(raw);stream.flush();os.fsync(stream.fileno())
    except BaseException:raise

def claim(root,task_id,lock):
    if not isinstance(task_id,str) or not _ID.fullmatch(task_id):raise ValueError('invalid task ID')
    validate_lock(lock);root=Path(root)
    if not root.is_dir():raise RuntimeError('declared output root is missing')
    path=root/task_id
    path.mkdir(mode=0o700,exist_ok=False)
    _exclusive_json(path/'OWNER.json',{'task_id':task_id,'lock':lock,'contract_version':1})
    return path

def append_event(task_dir,task_id,state,*,expected_owner_sha256,slurm_id=None,accounting_state=None,account=None,partition=None,gpu_type=None):
    path=Path(task_dir)
    if not isinstance(expected_owner_sha256,str) or not _HEX.fullmatch(expected_owner_sha256) or sha(path/'OWNER.json')!=expected_owner_sha256:
        raise RuntimeError('owner identity is not externally pinned')
    owner=json.loads((path/'OWNER.json').read_text())
    if owner.get('task_id')!=task_id or path.name!=task_id or not _ID.fullmatch(task_id):raise RuntimeError('task ownership mismatch')
    validate_lock(owner['lock'])
    if state not in _STATES:raise ValueError('unknown state')
    if state in {'SUBMITTED','RUNNING','COMPLETE_VALID','INVALID_CORRECTNESS','RESOURCE_ABORT','INFRA_FAILURE'}:
        if not isinstance(slurm_id,str) or not _JOB.fullmatch(slurm_id):raise ValueError('Slurm job ID required')
        if not isinstance(accounting_state,str) or not accounting_state.strip():raise ValueError('scheduler/accounting state required')
        if account!='ml_at_uva' or partition!='gpu':raise ValueError('wrong account or GPU partition')
        if state=='COMPLETE_VALID' and (gpu_type!='NVIDIA RTX A6000' or accounting_state!='COMPLETED'):raise ValueError('COMPLETED accounting and verified A6000 required for valid completion')
    elif any(x is not None for x in (slurm_id,accounting_state,account,partition,gpu_type)):raise ValueError('unreleased state cannot claim scheduler identity')
    existing=sorted(path.glob('event_*.json'))
    previous=None;prior_job=None;prior_sha=expected_owner_sha256
    for i,file in enumerate(existing):
        if file.name!=f'event_{i:04d}.json':raise RuntimeError('noncontiguous receipt sequence')
        event=json.loads(file.read_text())
        if event.get('seq')!=i or event.get('task_id')!=task_id or event.get('previous_sha256')!=prior_sha:raise RuntimeError('receipt identity or chain mismatch')
        prior_sha=sha(file)
        if i==0 and event.get('state')!='READY':raise RuntimeError('receipt must begin READY')
        if i and event.get('state') not in _TRANSITIONS.get(previous,set()):raise RuntimeError('invalid historical state transition')
        previous=event.get('state')
        if event.get('slurm_id') is not None:
            if prior_job is not None and event['slurm_id']!=prior_job:raise RuntimeError('scheduler job changed in same attempt')
            prior_job=event['slurm_id']
    if not existing and state!='READY':raise RuntimeError('first receipt must be READY')
    if existing and state not in _TRANSITIONS.get(previous,set()):raise RuntimeError('invalid state transition')
    if prior_job is not None and slurm_id!=prior_job:raise RuntimeError('scheduler job changed in same attempt')
    event={'seq':len(existing),'task_id':task_id,'state':state,'slurm_id':slurm_id,'accounting_state':accounting_state,'account':account,'partition':partition,'gpu_type':gpu_type,'previous_sha256':prior_sha}
    _exclusive_json(path/f'event_{len(existing):04d}.json',event)
    return event
