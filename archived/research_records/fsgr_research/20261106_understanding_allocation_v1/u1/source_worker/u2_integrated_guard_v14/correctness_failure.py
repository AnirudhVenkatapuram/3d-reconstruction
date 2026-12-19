"""Exclusive failure marker for a pre-owned correctness task."""
import hashlib,json,os,re
from pathlib import Path

TASK=re.compile(r'^U2-t0[24]-(?:42|43)-[01]-(?:N|Z|S|F|R|A|T|FA)$')
JOB=re.compile(r'^\d+(?:_\d+)?$')

def failure_sink(task_dir,task_id,owner_sha256,slurm_id):
    root=Path(task_dir);owner=root/'OWNER.json'
    if not TASK.fullmatch(task_id) or root.name!=task_id or not JOB.fullmatch(slurm_id):raise ValueError('invalid task or job identity')
    raw=owner.read_bytes()
    if hashlib.sha256(raw).hexdigest()!=owner_sha256 or json.loads(raw).get('task_id')!=task_id:raise RuntimeError('owner mismatch')
    def write(exc):
        record={'task_id':task_id,'slurm_id':slurm_id,'status':'CORRECTNESS_FAILURE','error_type':type(exc).__name__,'science_result':False,'requires_sacct_reconciliation':True}
        fd=os.open(root/'CORRECTNESS_FAILURE.json',os.O_WRONLY|os.O_CREAT|os.O_EXCL,0o600)
        with os.fdopen(fd,'w') as f:json.dump(record,f,sort_keys=True);f.write('\n');f.flush();os.fsync(f.fileno())
    return write
