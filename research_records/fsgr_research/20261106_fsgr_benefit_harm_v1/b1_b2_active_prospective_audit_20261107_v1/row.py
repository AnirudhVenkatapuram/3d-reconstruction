"""CPU-only prospective canonical substitution; does not execute provider factory."""
import ast,copy,hashlib,importlib.util,json,os,sys,traceback,types
from pathlib import Path
BASE=Path(__file__).resolve().parent.parent
V4=BASE/'b2_scientific_runner_20261107_v4'
SERDIR=BASE/'b1_b2_spec_bound_serializer_20261107_v1'
sys.path[:0]=[str(Path(__file__).resolve().parent),str(SERDIR),str(V4)]
import canonical_config as serializer
from compare import compare,canonical
RECEIPT=BASE/'b1_master_20261107_v2/FULL_CONFIG_RECEIPT_22617004.json'
RECEIPT_SHA='2779a2dda687a5a57cbb3e5c5424f27651e4a9381a298b432875d8f896acbb8c'
JOURNALS=BASE/'b1_b2_full_config_audit_20261107_v1/AUDIT_22617004'
SPEC_SHA='01f9f075ab07bafe4aa13d00617434397ed1c43366a931625107c9690445072f'
def sha(raw):return hashlib.sha256(raw).hexdigest()
def target_from_source(path,clsname,trainer):
    name='_prospective_'+clsname
    if name in sys.modules:raise ValueError('module collision')
    ms=importlib.util.spec_from_file_location(name,path);mod=importlib.util.module_from_spec(ms);sys.modules[name]=mod;ms.loader.exec_module(mod);real_build=mod.build
    tree=ast.parse(Path(path).read_text());func=next(x for x in tree.body if isinstance(x,ast.FunctionDef) and x.name=='build');cls=next(x for x in func.body if isinstance(x,ast.ClassDef) and x.name==clsname)
    func.body=[cls,ast.Return(value=ast.Name(id=clsname,ctx=ast.Load()))];ast.fix_missing_locations(tree)
    exec(compile(ast.Module(body=[func],type_ignores=[]),str(path),'exec'),vars(mod));mod.Trainer=trainer;target=mod.build(None);mod.build=real_build
    return target

def baseline(task):
    raw=RECEIPT.read_bytes()
    if sha(raw)!=RECEIPT_SHA:raise ValueError('paused receipt hash')
    receipt=json.loads(raw);rows=receipt['rows'];expected={f'{c}_s{s}_{a}' for c in ('t02','t04') for s in (42,43) for a in ('N','Z','C00','C10','C01','C11')}
    if receipt.get('status')!='PASS' or receipt.get('job_id')!='22617004' or len(rows)!=24 or {r['task_id'] for r in rows}!=expected or any(r['status']!='PASS' or r['returncode']!=0 for r in rows):raise ValueError('incomplete receipt')
    row=next(r for r in rows if r['task_id']==task);journal=(JOURNALS/(task+'.jsonl')).read_bytes()
    if sha(journal)!=row['journal_sha256']:raise ValueError('journal hash')
    records=[json.loads(x) for x in journal.splitlines()];full=[r for r in records if r.get('event')=='FULL_CONFIG' and r.get('status')=='PASS']
    if len(full)!=1 or full[0]['sha256']!=row['config_sha256'] or sha(canonical(full[0]['canonical']))!=row['config_sha256']:raise ValueError('baseline config hash')
    return full[0]['canonical']
def draft(task,descriptor,output):
    paused=baseline(task);active=copy.deepcopy(paused);p=dict(paused['fields']);a=dict(active['fields']);a['_target']=descriptor;a['output_dir']={'kind':'path','value':str(output)}
    active['fields']=[[name,a[name]] for name,_ in active['fields']]
    replacement={k:{'before':p[k],'after':a[k]} for k in ('_target','output_dir')}
    result=compare(paused,active,replacement)
    return {'status':'PROSPECTIVE_DRAFT_NO_RELEASE','task_id':task,'comparison':result,'replacements':replacement,'actual_active_config_constructed':False,'actual_provider_factory_called':False,'trainer_instantiated':False,'trainer_setup':False}

def main():
    if os.environ.get('CUDA_VISIBLE_DEVICES')!='' or not os.environ.get('SLURM_JOB_ID'):raise RuntimeError('CPU Slurm and hidden CUDA required')
    task,output,record=sys.argv[1:];arm=task.rsplit('_',1)[1];kind='NZ' if arm in ('N','Z') else 'C';clsname='NZDiagnosticTrainer' if kind=='NZ' else 'B2DiagnosticTrainer';path=V4/('provider_nz.py' if kind=='NZ' else 'provider_c.py')
    with Path(record).open('x') as f:
        def write(x):f.write(json.dumps(x,sort_keys=True)+'\n');f.flush();os.fsync(f.fileno())
        try:
            write({'event':'START','task':task})
            from nerfstudio.engine.trainer import Trainer
            old_init,old_setup=Trainer.__init__,Trainer.setup
            def blocked(*a,**k):raise RuntimeError('REAL_TRAINER_INIT_AND_SETUP_FORBIDDEN')
            Trainer.__init__=blocked;Trainer.setup=blocked
            try:
                serializer.TRUSTED_SPEC_SHA256=SPEC_SHA
                with serializer.source_authority():
                    target=target_from_source(path,clsname,Trainer);descriptor=serializer.canonical(target)
                    result=draft(task,descriptor,output)
            finally:Trainer.__init__=old_init;Trainer.setup=old_setup
            write({'event':'DRAFT','result':result});write({'event':'END','status':'PASS_DRAFT_ONLY'})
        except BaseException as exc:
            write({'event':'END','status':'ERROR','type':type(exc).__name__,'error':str(exc),'traceback':traceback.format_exc()});raise
if __name__=='__main__':main()
