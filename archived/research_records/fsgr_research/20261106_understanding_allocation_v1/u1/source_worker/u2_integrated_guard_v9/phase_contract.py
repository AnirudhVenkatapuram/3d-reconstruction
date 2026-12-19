"""Offline U2 gate/accounting audit candidate; no queue access or submission."""
import hashlib,json,re
from pathlib import Path
from decimal import Decimal
from campaign_worker import all_rows

CHECKS={'restored_state','first_rgb_photo','native_wrapper_identity','teacher_frozen_nonzero_feature','sham_zero_feature','feature_route_gradient_parity','adc_absgrad_separation','camera_and_exposure','shift_placement','actual_gpu_a6000'}
_TERMINAL={'COMPLETED','FAILED','CANCELLED','TIMEOUT','OUT_OF_MEMORY','NODE_FAIL','PREEMPTED'}
_GPU=re.compile(r'(?:^|,)gres/gpu(?::[^=,]+)?=(\d+)(?:,|$)')

def sha(path):
 h=hashlib.sha256()
 with Path(path).open('rb') as f:
  for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
 return h.hexdigest()

def load_pinned(path,expected):
 if sha(path)!=expected:raise RuntimeError('receipt identity mismatch')
 return json.loads(Path(path).read_text())

def assess_gate(spec,correctness,live_inventory,probe_accounting_text):
    """Returns review status only; this function cannot release work."""
    failures=[]
    if spec.get('phase')!='U2' or spec.get('array_count')!=64 or spec.get('array_throttle')!=2 or spec.get('gpu_hour_cap')!=68:
        failures.append('phase/central-array/cap mismatch')
    if spec.get('max_probe_count')!=8 or spec.get('probe_gpu_hour_cap')!=4:failures.append('probe cap mismatch')
    if correctness.get('status')!='PASS' or set(correctness.get('checks',{}))!=CHECKS or not all(v is True for v in correctness.get('checks',{}).values()):
        failures.append('missing or failing correctness check')
    probes=correctness.get('probe_jobs')
    if not isinstance(probes,list) or not 1<=len(probes)<=8 or any(not re.fullmatch(r'\d+(?:_\d+)?',str(j)) for j in probes or []):failures.append('invalid probe job inventory')
    if len(set(probes or []))!=len(probes or []):failures.append('duplicate correctness job')
    try:
        accounting=parse_sacct(probe_accounting_text)
        if set(accounting)!=set(probes or []):failures.append('probe accounting job inventory mismatch')
        total=0
        for job,entry in accounting.items():
            if entry['state']!='COMPLETED' or entry['exit_code']!='0:0' or entry['gpu_count']!=1:failures.append('invalid probe accounting '+job)
            total+=entry['elapsed_seconds']
        if total>4*3600:failures.append('probe GPU-hour cap exceeded')
    except (ValueError,TypeError,AttributeError):
        failures.append('unparseable probe accounting')
    if not isinstance(live_inventory,dict) or live_inventory.get('snapshot_complete') is not True or not isinstance(live_inventory.get('project_gpu_jobs'),list):
        failures.append('missing complete live project GPU inventory')
    elif live_inventory['project_gpu_jobs']:
        failures.append('another project GPU job is pending/running')
    return {'status':'ELIGIBLE_FOR_MASTER_REVIEW' if not failures else 'FAIL_CLOSED','failures':failures,'launch_allowed':False}

def parse_sacct(text):
    """Parse `sacct -X -P -n -o JobIDRaw,State,ElapsedRaw,AllocTRES,ExitCode`."""
    result={}
    for lineno,line in enumerate(text.splitlines(),1):
        if not line.strip():continue
        fields=line.rstrip('|').split('|')
        if len(fields)!=5:raise ValueError('unexpected sacct row at '+str(lineno))
        job,state,elapsed,tres,exitcode=fields
        if not re.fullmatch(r'\d+(?:_\d+)?',job):raise ValueError('unsupported Slurm ID')
        if job in result:raise ValueError('duplicate Slurm accounting row')
        try:seconds=int(elapsed)
        except ValueError:raise ValueError('invalid elapsed seconds')
        if seconds<0:raise ValueError('negative elapsed seconds')
        gpu=_GPU.search(tres)
        result[job]=dict(state=state.split()[0].rstrip('+'),elapsed_seconds=seconds,gpu_count=int(gpu.group(1)) if gpu else None,exit_code=exitcode)
    return result

def audit_array(array_id,sacct_text,row_receipts,other_sacct_text,expected_other_job_ids):
    """Account all 64 row indices. No inferred successful result from Slurm alone."""
    if not re.fullmatch(r'\d+',str(array_id)):raise ValueError('invalid central array ID')
    if not isinstance(expected_other_job_ids,list) or not expected_other_job_ids or len(set(expected_other_job_ids))!=len(expected_other_job_ids):raise ValueError('non-array GPU job inventory required')
    if any(not isinstance(j,str) or not re.fullmatch(r'\d+(?:_\d+)?',j) for j in expected_other_job_ids):raise ValueError('invalid non-array GPU job ID')
    accounting=parse_sacct(sacct_text); other=parse_sacct(other_sacct_text); rows=all_rows(); gaps=[]; cost=0; outcomes=[]
    if set(other)!=set(expected_other_job_ids):gaps.append('non-array GPU accounting inventory mismatch')
    for job,a in other.items():
        if job.split('_')[0]==str(array_id):gaps.append('array job double counted in non-array accounting');continue
        if a['state'] not in _TERMINAL:gaps.append('non-array GPU job not terminal '+job)
        if a['elapsed_seconds'] and a['gpu_count']!=1:gaps.append('missing non-array GPU allocation '+job)
        if a['gpu_count']==1:cost+=a['elapsed_seconds']
    expected={f'{array_id}_{i}' for i in range(64)}
    extras=set(accounting)-expected-{str(array_id)}
    if extras:gaps.append('unexpected accounting jobs: '+','.join(sorted(extras)))
    for index,row in enumerate(rows):
        job=f'{array_id}_{index}'; a=accounting.get(job); receipt=row_receipts.get(row['task_id'])
        if a is None:
            gaps.append('missing accounting '+job); outcomes.append(dict(task_id=row['task_id'],status='ACCOUNTING_GAP'));continue
        if a['elapsed_seconds'] and a['gpu_count']!=1:gaps.append('missing or invalid GPU allocation '+job)
        if a['gpu_count']==1:cost+=a['elapsed_seconds']
        if a['state'] not in _TERMINAL:
            outcomes.append(dict(task_id=row['task_id'],status='PENDING_OR_RUNNING',slurm_state=a['state']));continue
        if not isinstance(receipt,dict) or receipt.get('task_id')!=row['task_id'] or receipt.get('slurm_id')!=job:
            gaps.append('missing/mismatched task receipt '+job);outcomes.append(dict(task_id=row['task_id'],status='RECEIPT_GAP'));continue
        status=receipt.get('status')
        if status=='COMPLETE_VALID' and (a['state']!='COMPLETED' or a['exit_code']!='0:0' or a['gpu_count']!=1 or a['elapsed_seconds']<=0 or receipt.get('gpu_type')!='NVIDIA RTX A6000' or receipt.get('audit_pass') is not True):
            gaps.append('invalid claimed complete '+job);status='INVALID_RECEIPT'
        if status not in {'COMPLETE_VALID','INVALID_CORRECTNESS','RESOURCE_ABORT','INFRA_FAILURE'}:
            gaps.append('invalid terminal status '+job);status='INVALID_RECEIPT'
        outcomes.append(dict(task_id=row['task_id'],status=status,slurm_state=a['state']))
    if set(row_receipts)-{r['task_id'] for r in rows}:gaps.append('unexpected task receipt IDs')
    hours=Decimal(cost)/Decimal(3600)
    if hours>68:gaps.append('phase GPU-hour cap exceeded')
    active=sum(1 for x in outcomes if x['status']=='PENDING_OR_RUNNING')
    return dict(status='ACCOUNTED' if not gaps and not active else 'INCOMPLETE_OR_GAP',gaps=gaps,active=active,
                allocated_gpu_seconds=cost,allocated_gpu_hours=str(hours),outcomes=outcomes,launch_allowed=False)
