"""CPU audit of actual legacy config + actual pure factory; no trainer setup."""
import hashlib,importlib.util,json,os,sys,traceback
from pathlib import Path
from unittest.mock import patch
ROOT=Path(__file__).resolve().parent;BASE=ROOT.parent
PURE=BASE/'b2_pure_config_factory_20261107_v1';sys.path.insert(0,str(PURE))
import canonical_config as serializer
import audit_bridge
from compare import compare,canonical
RECEIPT=BASE/'b1_master_20261107_v2/FULL_CONFIG_RECEIPT_22617004.json';RECEIPT_SHA='2779a2dda687a5a57cbb3e5c5424f27651e4a9381a298b432875d8f896acbb8c';JOURNALS=BASE/'b1_b2_full_config_audit_20261107_v1/AUDIT_22617004'
AUDIT_SOURCE_SPEC_SHA='a98ea80f3174ab3574bdfe91e0c3527ccf4d6cd04702735e2ca9fba894d603df'
def digest(raw):return hashlib.sha256(raw).hexdigest()
def emit(f,x):f.write(json.dumps(x,sort_keys=True,allow_nan=False)+'\n');f.flush();os.fsync(f.fileno())
def import_pinned(path,expected,name):
    if digest(Path(path).read_bytes())!=expected:raise ValueError('source hash '+name)
    if name in sys.modules:raise ValueError('module collision')
    spec=importlib.util.spec_from_file_location(name,path);mod=importlib.util.module_from_spec(spec);sys.modules[name]=mod;spec.loader.exec_module(mod);return mod

def paused(task):
    raw=RECEIPT.read_bytes()
    if digest(raw)!=RECEIPT_SHA:raise ValueError('receipt hash')
    r=json.loads(raw);rows=r['rows'];expected={f'{c}_s{s}_{a}' for c in ('t02','t04') for s in (42,43) for a in ('N','Z','C00','C10','C01','C11')}
    if r.get('status')!='PASS' or len(rows)!=24 or {x['task_id'] for x in rows}!=expected or any(x['status']!='PASS' or x['returncode']!=0 for x in rows):raise ValueError('receipt rows')
    entry=next(x for x in rows if x['task_id']==task);raw=(JOURNALS/(task+'.jsonl')).read_bytes()
    if digest(raw)!=entry['journal_sha256']:raise ValueError('journal hash')
    x=[j for j in map(json.loads,raw.splitlines()) if j.get('event')=='FULL_CONFIG' and j.get('status')=='PASS']
    if len(x)!=1 or x[0]['sha256']!=entry['config_sha256'] or digest(canonical(x[0]['canonical']))!=entry['config_sha256']:raise ValueError('paused hash')
    return x[0]['canonical']

def go(spec,task,out,emit_event):
    from nerfstudio.engine.trainer import Trainer
    def prohibited(*a,**k):raise RuntimeError('REAL_TRAINER_INIT_OR_SETUP_FORBIDDEN')
    arm=spec['arm'];kind='NZ' if arm in ('N','Z') else 'C';provider_path=PURE/('provider_nz.py' if kind=='NZ' else 'provider_c.py')
    source=json.loads((PURE/'SOURCE_SPEC.json').read_text());source_pin=source['providers'][kind]['sha256']
    if spec['audit_source_spec_sha256']!=AUDIT_SOURCE_SPEC_SHA or digest((PURE/'SOURCE_SPEC.json').read_bytes())!=AUDIT_SOURCE_SPEC_SHA:raise ValueError('audit source spec hash')
    with patch.object(Trainer,'__init__',prohibited),patch.object(Trainer,'setup',prohibited):
        config,constructed=audit_bridge.construct_in_subprocess(spec)
        emit_event({'event':'LEGACY_CONSTRUCTED','receipt':constructed,'trainer_setup':False})
        provider=import_pinned(provider_path,source_pin,'_pure_provider_'+kind)
        result=provider.build_config(config,out)
        serializer.TRUSTED_SPEC_SHA256=spec['audit_source_spec_sha256']
        try:
            with serializer.source_authority():active=serializer.canonical(result)
        finally:serializer.TRUSTED_SPEC_SHA256=None
    before=paused(task);p=dict(before['fields']);a=dict(active['fields']);replacement={k:{'before':p[k],'after':a[k]} for k in ('_target','output_dir')}
    cmp=compare(before,active,replacement)
    emit_event({'event':'COMPARISON','result':cmp,'replacements':replacement,'status':'AUDIT_ONLY_NOT_RELEASE'})
    return cmp

def main():
    task,spec_path,out,journal=sys.argv[1:]
    with Path(journal).open('x') as f:
        try:
            emit(f,{'event':'START','task':task})
            if os.environ.get('CUDA_VISIBLE_DEVICES')!='' or not os.environ.get('SLURM_JOB_ID'):raise RuntimeError('CPU Slurm only')
            spec=json.loads(Path(spec_path).read_text());expected=f"{spec['capture']}_s{spec['seed']}_{spec['arm']}"
            if expected!=task:raise ValueError('row identity')
            go(spec,task,out,lambda x:emit(f,x));emit(f,{'event':'END','status':'PASS_AUDIT_NOT_RELEASE'})
        except BaseException as e:
            emit(f,{'event':'END','status':'ERROR','type':type(e).__name__,'error':str(e),'traceback':traceback.format_exc()});raise
if __name__=='__main__':main()
