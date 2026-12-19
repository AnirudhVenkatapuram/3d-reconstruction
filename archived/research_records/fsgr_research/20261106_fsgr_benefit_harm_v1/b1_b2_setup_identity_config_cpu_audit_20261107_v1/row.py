"""CPU audit of actual legacy config + actual pure factory; no trainer setup."""
import builtins,hashlib,importlib.util,json,os,sys,traceback
from pathlib import Path
from unittest.mock import patch
ROOT=Path(__file__).resolve().parent;BASE=ROOT.parent
PURE=BASE/'b2_v7_pure_setup_identity_repair_20261107_v2';sys.path.insert(0,str(PURE))
import canonical_config as serializer
import audit_bridge
import config_lock
import layout
from compare import compare,canonical
RECEIPT=BASE/'b1_master_20261107_v2/FULL_CONFIG_RECEIPT_22617004.json';RECEIPT_SHA='2779a2dda687a5a57cbb3e5c5424f27651e4a9381a298b432875d8f896acbb8c';JOURNALS=BASE/'b1_b2_full_config_audit_20261107_v1/AUDIT_22617004'
AUDIT_SOURCE_SPEC_SHA='019475be0f08667c014c87f6e383d4b6fb0818dbf1987f63423cb19694976535'
def digest(raw):return hashlib.sha256(raw).hexdigest()
def emit(f,x):f.write(json.dumps(x,sort_keys=True,allow_nan=False)+'\n');f.flush();os.fsync(f.fileno())
V5=BASE/'b2_scientific_runner_20261107_v5'
GATE_SHA='1f6bffcb40afcefd468d68ddd9da4bf17d9c7ca640a1bcec3564b10a0beedb9d'
AUTH_SHA='65046d1e6b19f78dc6158654f963846f3426ef9e9eb6dbc12de0dc27f9c44ac8'

def _private_load(path,expected,name,overrides):
    path=Path(path);raw=path.read_bytes()
    if digest(raw)!=expected:raise ValueError('source hash '+name)
    if name in sys.modules:raise ValueError('private module collision')
    spec=importlib.util.spec_from_file_location(name,path);mod=importlib.util.module_from_spec(spec)
    original_import=builtins.__import__
    def private_import(module,globals=None,locals=None,fromlist=(),level=0):
        if level==0 and module in overrides:return overrides[module]
        return original_import(module,globals,locals,fromlist,level)
    local_builtins=dict(vars(builtins));local_builtins['__import__']=private_import;mod.__dict__['__builtins__']=local_builtins
    sys.modules[name]=mod
    try:exec(compile(raw,str(path),'exec'),mod.__dict__)
    except BaseException:
        del sys.modules[name];raise
    return mod

def import_pinned(path,expected,name):
    # Private per-module overrides do not alter global names in sys.modules.
    authority=_private_load(V5/'launch_authority.py',AUTH_SHA,name+'_authority',{})
    if authority.MASTER_RELEASE_RECEIPT_SHA256 is not None:raise RuntimeError('unexpected release authority')
    gate=_private_load(V5/'release_gate.py',GATE_SHA,name+'_gate',{'launch_authority':authority})
    return _private_load(path,expected,name,{'release_gate':gate})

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

def go(spec,task,authority_path,emit_event):
    from nerfstudio.engine.trainer import Trainer
    def prohibited(*a,**k):raise RuntimeError('REAL_TRAINER_INIT_OR_SETUP_FORBIDDEN')
    arm=spec['arm'];kind='NZ' if arm in ('N','Z') else 'C';provider_path=PURE/('provider_nz.py' if kind=='NZ' else 'provider_c.py')
    source=json.loads((PURE/'SOURCE_SPEC.json').read_text());source_pin=source['providers'][kind]['sha256']
    rows=json.loads((PURE/'CONFIG_ROWS_DRAFT.json').read_text())['rows'];source_sha=digest((PURE/'SOURCE_SPEC.json').read_bytes())
    if source_sha!=AUDIT_SOURCE_SPEC_SHA:raise ValueError('audit source spec hash')
    auth_sha=digest(Path(authority_path).read_bytes());failures=0
    with patch.object(Trainer,'__init__',prohibited),patch.object(Trainer,'setup',prohibited):
        config,constructed=audit_bridge.construct_in_subprocess(spec)
        emit_event({'event':'LEGACY_CONSTRUCTED','receipt':constructed,'trainer_setup':False})
        provider=import_pinned(provider_path,source_pin,'_pure_provider_'+kind)
        for repeat in (0,1):
            task_id=f"B2_{spec['capture']}_s{spec['seed']}_r{repeat}_{arm}_off_splatfacto_vggt"
            try:
                entry=rows[task_id];out=Path(entry['setup_output_dir']);live=provider.build_config(config,out)
                contract=json.loads(Path(entry['contract_path']).read_text());base_records=[json.loads(x) for x in Path(contract['journal_path']).read_bytes().splitlines()];base=next(x['canonical'] for x in base_records if x.get('event')=='FULL_CONFIG' and x.get('status')=='PASS');fields=dict(base['fields']);rel=fields['relative_model_dir'];
                if not isinstance(rel,dict) or rel.get('kind')!='path':raise ValueError('baseline checkpoint relative path')
                checkpoint=out/fields['experiment_name']/fields['method_name']/fields['timestamp']/rel['value']
                run_spec={'capture':spec['capture'],'seed':spec['seed'],'arm':arm,'task_id':task_id,'output_dir':str(out.parent),'setup_output_root':str(out.parent),'setup_output_dir':str(out),'checkpoint_output_dir':str(checkpoint),'config_authority_path':str(authority_path),'config_contract_path':entry['contract_path'],'source_and_input_sha256':{str(serializer.SPEC_PATH.resolve()):source_sha}}
                layout.validate_config(live,run_spec)
                with patch.object(config_lock,'AUTHORITY_SHA256',auth_sha):result=config_lock.verify_live_config(live,run_spec)
                emit_event({'event':'REPEAT_COMPARISON','task_id':task_id,'result':result,'status':'PASS_AUDIT_NOT_RELEASE'})
            except BaseException as exc:
                failures+=1;emit_event({'event':'REPEAT_COMPARISON','task_id':task_id,'status':'ERROR','type':type(exc).__name__,'error':str(exc),'traceback':traceback.format_exc()})
    if failures:raise RuntimeError(f'{failures} repeat config comparisons failed')


def main():
    task,spec_path,authority_path,journal=sys.argv[1:]
    with Path(journal).open('x') as f:
        seen=set()
        def record(x):
            if x.get('event')=='REPEAT_COMPARISON':seen.add(x['task_id'])
            emit(f,x)
        try:
            emit(f,{'event':'START','task':task})
            if os.environ.get('CUDA_VISIBLE_DEVICES')!='' or not os.environ.get('SLURM_JOB_ID'):raise RuntimeError('CPU Slurm only')
            spec=json.loads(Path(spec_path).read_text());expected=f"{spec['capture']}_s{spec['seed']}_{spec['arm']}"
            if expected!=task:raise ValueError('row identity')
            go(spec,task,authority_path,record);emit(f,{'event':'END','status':'PASS_AUDIT_NOT_RELEASE'})
        except BaseException as e:
            parts=task.split('_')
            if len(parts)==3:
                for rep in (0,1):
                    task_id=f'B2_{parts[0]}_{parts[1]}_r{rep}_{parts[2]}_off_splatfacto_vggt'
                    if task_id not in seen:record({'event':'REPEAT_COMPARISON','task_id':task_id,'status':'ERROR','type':type(e).__name__,'error':str(e),'stage':'before_repeat'})
            emit(f,{'event':'END','status':'ERROR','type':type(e).__name__,'error':str(e),'traceback':traceback.format_exc()});raise
if __name__=='__main__':main()
