"""No-overwrite resource failure marker; terminal state requires Slurm audit."""
import hashlib,json,os,re
from pathlib import Path
_TASK=re.compile(r'^U2-t0[24]-(?:42|43)-[01]-(?:N|Z|S|F|R|A|T|FA)$')
_JOB=re.compile(r'^\d+(?:_\d+)?$')

def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def abort_marker_sink(task_dir,*,task_id,owner_sha256,slurm_id):
    root=Path(task_dir);owner=root/'OWNER.json'
    if not _TASK.fullmatch(task_id) or root.name!=task_id or not _JOB.fullmatch(slurm_id):raise ValueError('invalid task or Slurm identity')
    if sha(owner)!=owner_sha256 or json.loads(owner.read_text()).get('task_id')!=task_id:raise RuntimeError('task owner mismatch')
    def write(record):
        if record.get('task_id')!=task_id or record.get('status')!='RESOURCE_ABORT' or record.get('algorithmic_point_cap') is not False or record.get('limit')!=5_000_000:
            raise RuntimeError('invalid resource-abort evidence')
        if not isinstance(record.get('projected'),int) or record['projected']<=5_000_000:raise RuntimeError('invalid abort population')
        marker=dict(record,slurm_id=slurm_id,requires_sacct_reconciliation=True,science_result=False)
        raw=(json.dumps(marker,sort_keys=True,indent=2)+'\n').encode()
        fd=os.open(root/'RESOURCE_ABORT.json',os.O_WRONLY|os.O_CREAT|os.O_EXCL,0o600)
        with os.fdopen(fd,'wb') as f:f.write(raw);f.flush();os.fsync(f.fileno())
    return write
