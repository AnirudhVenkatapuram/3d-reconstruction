"""Cooperative project GPU lease; no job submission or forced lock removal.

All project GPU users must voluntarily acquire the same shared directory lock
and register all jobs. This cannot constrain non-cooperating processes.
"""
import hashlib,json,os,re,subprocess,uuid
from pathlib import Path

_TERMINAL={'COMPLETED','FAILED','CANCELLED','TIMEOUT','OUT_OF_MEMORY','NODE_FAIL','PREEMPTED','BOOT_FAIL','DEADLINE'}
_ACTIVE={'PENDING','RUNNING','CONFIGURING','COMPLETING','SUSPENDED','REQUEUED','RESIZING','SIGNALING','STAGE_OUT'}
_ID=re.compile(r'^\d+(?:_\d+)?$')

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def run(argv):
    p=subprocess.run(argv,text=True,capture_output=True,check=True,timeout=30)
    return p.stdout

def registry(path,expected_sha):
    p=Path(path)
    if not isinstance(expected_sha,str) or len(expected_sha)!=64 or sha(p)!=expected_sha:raise RuntimeError('project job registry missing or changed')
    data=json.loads(p.read_text())
    if set(data)!={'schema','project','job_ids'} or data['schema']!=1 or data['project']!='understanding_allocation' or not isinstance(data['job_ids'],list):
        raise RuntimeError('invalid project job registry')
    ids=data['job_ids']
    if len(set(ids))!=len(ids) or any(not isinstance(j,str) or not re.fullmatch(r'\d+',j) for j in ids):raise RuntimeError('invalid registered job IDs')
    return ids

def live_recheck(registry_path,registry_sha,*,user,allow_array=None,runner=run):
    ids=registry(registry_path,registry_sha)
    if not isinstance(user,str) or not re.fullmatch(r'[a-zA-Z0-9_-]+',user):raise ValueError('invalid scheduler user')
    if allow_array is not None and (not re.fullmatch(r'\d+',str(allow_array)) or str(allow_array) not in ids):raise RuntimeError('central array is not registered')
    q=runner(['squeue','--array','-h','-u',user,'-o','%i|%T']); live={}
    for line in q.splitlines():
        fields=line.split('|')
        if len(fields)!=2 or not _ID.fullmatch(fields[0]):raise RuntimeError('unparseable live scheduler inventory')
        jid,state=fields;base=jid.split('_')[0]
        if base in ids:
            if base==str(allow_array) and '_' not in jid:raise RuntimeError('unexpanded central array job in live inventory')
            if state not in _ACTIVE:raise RuntimeError('unknown live scheduler state')
            live[jid]=state
    other=[j for j in live if j.split('_')[0]!=str(allow_array)]
    if other:raise RuntimeError('another registered project job is live: '+','.join(sorted(other)))
    running=sum(state in {'RUNNING','COMPLETING'} for j,state in live.items() if j.split('_')[0]==str(allow_array))
    if running>2:raise RuntimeError('central project array exceeds two live GPU jobs')
    noncentral=[x for x in ids if x!=str(allow_array)]
    if noncentral:
        a=runner(['sacct','-X','-P','-n','-j',','.join(noncentral),'--format=JobIDRaw,State']);seen=set()
        for line in a.splitlines():
            if not line.strip():continue
            fields=line.rstrip('|').split('|')
            if len(fields)!=2 or not _ID.fullmatch(fields[0]):raise RuntimeError('unparseable accounting inventory')
            jid,state=fields;base=jid.split('_')[0]
            if base not in noncentral:raise RuntimeError('unexpected accounting record')
            seen.add(base);state=state.split()[0].rstrip('+')
            if state not in _TERMINAL:raise RuntimeError('registered noncentral job not terminal')
        if seen!=set(noncentral):raise RuntimeError('registered job accounting unavailable')
    return {'registered_jobs':ids,'live_registered':live,'central_running':running,'noncooperating_sessions_controlled':False}

class CooperativeLease:
    def __init__(self,shared_root,registry_path,registry_sha,*,user,runner=run):
        self.lock=Path(shared_root)/'understanding_allocation_gpu.lock';self.registry_path=Path(registry_path)
        self.registry_sha=registry_sha;self.user=user;self.runner=runner;self.token=None
    def acquire(self):
        if self.token is not None:raise RuntimeError('lease already held')
        registry(self.registry_path,self.registry_sha)
        self.lock.mkdir(mode=0o700,exist_ok=False)
        token=uuid.uuid4().hex;owner={'token':token,'pid':os.getpid(),'registry_sha256':self.registry_sha}
        # If this or the scheduler check fails, leave the lock for explicit review.
        with (self.lock/'OWNER.json').open('x') as f:json.dump(owner,f);f.flush();os.fsync(f.fileno())
        self.token=token
        return self.recheck()
    def _owner(self):
        if self.token is None:raise RuntimeError('lease not held')
        owner=json.loads((self.lock/'OWNER.json').read_text())
        if owner.get('token')!=self.token or owner.get('registry_sha256')!=self.registry_sha:raise RuntimeError('lease owner changed')
    def recheck(self,*,allow_array=None):
        self._owner()
        return live_recheck(self.registry_path,self.registry_sha,user=self.user,allow_array=allow_array,runner=self.runner)
    def register_array(self,job_id,new_registry_path):
        """Append one central array in a new immutable registry revision."""
        self._owner();self.recheck()
        if not isinstance(job_id,str) or not re.fullmatch(r'\d+',job_id):raise ValueError('invalid central array ID')
        ids=registry(self.registry_path,self.registry_sha)
        if job_id in ids:raise RuntimeError('central array already registered')
        next_path=Path(new_registry_path)
        if next_path.parent.resolve()!=self.registry_path.parent.resolve():raise RuntimeError('registry revision must share parent')
        data={'schema':1,'project':'understanding_allocation','job_ids':ids+[job_id]}
        raw=(json.dumps(data,sort_keys=True,indent=2)+'\n').encode()
        fd=os.open(next_path,os.O_WRONLY|os.O_CREAT|os.O_EXCL,0o600)
        with os.fdopen(fd,'wb') as f:f.write(raw);f.flush();os.fsync(f.fileno())
        new_sha=sha(next_path)
        temporary=self.lock/'OWNER.next.json'
        with temporary.open('x') as f:
            json.dump({'token':self.token,'pid':os.getpid(),'registry_sha256':new_sha},f);f.flush();os.fsync(f.fileno())
        os.replace(temporary,self.lock/'OWNER.json')
        self.registry_path=next_path;self.registry_sha=new_sha
        return {'registry_path':str(next_path),'registry_sha256':new_sha,'central_array':job_id}
    def release(self):
        self._owner();self.recheck()
        (self.lock/'OWNER.json').unlink();self.lock.rmdir();self.token=None
