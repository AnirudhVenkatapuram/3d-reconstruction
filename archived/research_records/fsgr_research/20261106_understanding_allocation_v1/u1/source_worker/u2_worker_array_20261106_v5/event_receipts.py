"""Exclusive event files and offline accounting comparison; no release."""
import hashlib,json,os,re
from pathlib import Path
from event_compare import _Captured,_TOKEN
from phase_contract import parse_sacct

class ReceiptRefused(RuntimeError):pass
HEX=re.compile(r'^[0-9a-f]{64}$')
TASK=re.compile(r'^U2-(t0[24])-(42|43)-([01])-(A|T)$')
JOB=re.compile(r'^\d+(?:_\d+)?$')
MATCH=('prefix','source_sha256','lineage_sha256','field_sha256','rng_sha256','camera_queue_sha256','camera_sampler_sha256','train_cameras_sha256','non_saliency_adc_sha256','strategy_settings_sha256')

def digest(raw):return hashlib.sha256(raw).hexdigest()
def _read_file(path):
    fd=os.open(path,os.O_RDONLY|getattr(os,'O_NOFOLLOW',0))
    with os.fdopen(fd,'rb') as f:return f.read()

def _write_new(path,raw):
    fd=os.open(path,os.O_WRONLY|os.O_CREAT|os.O_EXCL|getattr(os,'O_NOFOLLOW',0),0o600)
    with os.fdopen(fd,'wb') as f:f.write(raw);f.flush();os.fsync(f.fileno())

def write_event(task_dir,owner_sha,job_id,event,*,spec_sha,manifest_sha,input_sha):
    if type(event) is not _Captured or event.token is not _TOKEN:raise ReceiptRefused('internal event required')
    row=event.row;task=row.get('task_id');match=TASK.fullmatch(task or '')
    root=Path(task_dir)
    if not match or root.name!=task or not JOB.fullmatch(job_id or ''):raise ReceiptRefused('task or job invalid')
    if (row.get('capture'),row.get('seed'),row.get('repeat'),row.get('arm'))!=(match[1],int(match[2]),int(match[3]),match[4]):raise ReceiptRefused('task row mismatch')
    if any(not isinstance(h,str) or not HEX.fullmatch(h) for h in (owner_sha,spec_sha,manifest_sha,input_sha)):raise ReceiptRefused('missing hash binding')
    owner=_read_file(root/'OWNER.json')
    if digest(owner)!=owner_sha or json.loads(owner).get('task_id')!=task:raise ReceiptRefused('owner mismatch')
    before=event.before
    if before.get('observed_prior_operations')!=0 or before.get('boundary_count')!=301:raise ReceiptRefused('event coverage mismatch')
    if not isinstance(before.get('prefix'),dict) or any(not HEX.fullmatch(str(before['prefix'].get(k,''))) for k in ('checkpoint_sha256','sidecar_sha256','metadata_sha256')):raise ReceiptRefused('prefix hashes missing')
    if any(not HEX.fullmatch(str(before.get(k,''))) for k in MATCH if k!='prefix'):raise ReceiptRefused('state identity missing')
    comps=before.get('all_components')
    if not isinstance(comps,dict) or any(not HEX.fullmatch(str(comps.get(k,''))) for k in ('optimizers','schedulers','scaler')):raise ReceiptRefused('optimizer identity missing')
    masks=event.masks
    if set(masks)!={'clone','split'} or masks['clone'].shape!=masks['split'].shape or any(v.ndim!=1 or v.dtype.__str__()!='torch.bool' for v in masks.values()):raise ReceiptRefused('invalid mask schema')
    contents={k:bytes(v.to(dtype=__import__('torch').uint8).contiguous().numpy()) for k,v in masks.items()}
    receipt={'version':1,'phase':'U2','mode':'correctness','task_id':task,'row':row,'slurm_id':job_id,'owner_sha256':owner_sha,'spec_sha256':spec_sha,'manifest_sha256':manifest_sha,'input_sha256':input_sha,'before':before,'event_step':1100,'population':masks['clone'].numel(),'mask_sha256':{k:digest(v) for k,v in contents.items()}}
    encoded=(json.dumps(receipt,sort_keys=True,separators=(',',':'))+'\n').encode()
    for name in ('clone','split'):_write_new(root/('event_'+name+'.bin'),contents[name])
    _write_new(root/'EVENT.json',encoded)
    return digest(encoded)

def _read_event(root,expected_hash):
    root=Path(root);raw=_read_file(root/'EVENT.json')
    if not HEX.fullmatch(expected_hash or '') or digest(raw)!=expected_hash:raise ReceiptRefused('event receipt mismatch')
    r=json.loads(raw);m=TASK.fullmatch(r.get('task_id',''))
    if not m or root.name!=r['task_id'] or r.get('version')!=1 or r.get('phase')!='U2' or r.get('mode')!='correctness' or r.get('event_step')!=1100:raise ReceiptRefused('invalid event identity')
    if (r.get('row',{}).get('capture'),r.get('row',{}).get('seed'),r.get('row',{}).get('repeat'),r.get('row',{}).get('arm'),r.get('row',{}).get('task_id'))!=(m[1],int(m[2]),int(m[3]),m[4],r['task_id']):raise ReceiptRefused('row identity mismatch')
    if not JOB.fullmatch(str(r.get('slurm_id',''))):raise ReceiptRefused('invalid job identity')
    owner=_read_file(root/'OWNER.json')
    if digest(owner)!=r.get('owner_sha256') or json.loads(owner).get('task_id')!=r['task_id']:raise ReceiptRefused('owner changed')
    before=r.get('before')
    if not isinstance(before,dict) or not isinstance(before.get('prefix'),dict) or any(not HEX.fullmatch(str(before['prefix'].get(k,''))) for k in ('checkpoint_sha256','sidecar_sha256','metadata_sha256')):raise ReceiptRefused('invalid prefix identity')
    if any(not HEX.fullmatch(str(before.get(k,''))) for k in MATCH if k!='prefix'):raise ReceiptRefused('invalid pre-event identity')
    comps=before.get('all_components')
    if not isinstance(comps,dict) or any(not HEX.fullmatch(str(comps.get(k,''))) for k in ('optimizers','schedulers','scaler')):raise ReceiptRefused('invalid component identity')
    n=r.get('population');masks={}
    if type(n) is not int or n<0:raise ReceiptRefused('invalid population')
    for kind in ('clone','split'):
        data=_read_file(root/('event_'+kind+'.bin'))
        if len(data)!=n or digest(data)!=r.get('mask_sha256',{}).get(kind) or any(x not in (0,1) for x in data):raise ReceiptRefused('mask tampered or malformed')
        masks[kind]=data
    return r,masks

def collect(a_dir,a_sha,t_dir,t_sha,*,frozen,accounting_text):
    """Caller must independently authenticate frozen plan and sacct capture."""
    if not isinstance(frozen,dict) or set(frozen)!={'spec_sha256','manifest_sha256','source_sha256','input_sha256','jobs','accounting_sha256'}:raise ReceiptRefused('frozen collector contract required')
    if any(not HEX.fullmatch(str(frozen[k])) for k in ('spec_sha256','manifest_sha256','source_sha256','input_sha256','accounting_sha256')):raise ReceiptRefused('bad contract hash')
    if digest(accounting_text.encode())!=frozen['accounting_sha256']:raise ReceiptRefused('accounting identity mismatch')
    jobs=frozen['jobs']
    if not isinstance(jobs,list) or not 1<=len(jobs)<=8 or len(set(jobs))!=len(jobs) or any(not JOB.fullmatch(j) for j in jobs):raise ReceiptRefused('invalid complete probe inventory')
    try:accounting=parse_sacct(accounting_text)
    except (ValueError,TypeError) as exc:raise ReceiptRefused('invalid sacct input') from exc
    if set(accounting)!=set(jobs):raise ReceiptRefused('missing or extra accounting rows')
    if any(x['state']!='COMPLETED' or x['exit_code']!='0:0' or x['gpu_count']!=1 or x['elapsed_seconds']<=0 for x in accounting.values()):raise ReceiptRefused('non-complete or invalid allocation')
    if sum(x['elapsed_seconds'] for x in accounting.values())>14400:raise ReceiptRefused('correctness allocation cap exceeded')
    a,am=_read_event(a_dir,a_sha);t,tm=_read_event(t_dir,t_sha)
    if a['row'].get('arm')!='A' or t['row'].get('arm')!='T' or a['slurm_id']==t['slurm_id'] or any(x['slurm_id'] not in jobs for x in (a,t)):raise ReceiptRefused('invalid paired jobs')
    if any(a['row'].get(k)!=t['row'].get(k) or a['row'].get(k) is None for k in ('capture','seed','repeat')):raise ReceiptRefused('task pair mismatch')
    for r in (a,t):
        if any(r.get(k)!=frozen[k] for k in ('spec_sha256','manifest_sha256','input_sha256')) or r['before'].get('source_sha256')!=frozen['source_sha256']:raise ReceiptRefused('frozen source/input mismatch')
        if r['before'].get('observed_prior_operations')!=0 or r['before'].get('boundary_count')!=301:raise ReceiptRefused('incomplete lineage coverage')
    if any(a['before'].get(k)!=t['before'].get(k) or k not in a['before'] or k not in t['before'] for k in MATCH):raise ReceiptRefused('pre-event state or lineage mismatch')
    if any(a['before']['all_components'].get(k)!=t['before']['all_components'].get(k) or k not in a['before']['all_components'] or k not in t['before']['all_components'] for k in ('optimizers','schedulers','scaler')):raise ReceiptRefused('optimizer state mismatch')
    if a['population']!=t['population']:raise ReceiptRefused('population mismatch')
    counts={k:sum(x!=y for x,y in zip(am[k],tm[k])) for k in ('clone','split')}
    if sum(counts.values())==0:raise ReceiptRefused('zero typed selection difference')
    return {'status':'CONDITIONAL_SELECTION_DIFFERENCE','typed_xor':counts,'allocated_gpu_seconds':sum(x['elapsed_seconds'] for x in accounting.values()),'quality_result':False,'launch_allowed':False}
