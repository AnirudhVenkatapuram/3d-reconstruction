"""Slurm CPU audit: 24 constructions, two full config-lock checks per row."""
import hashlib,json,os,subprocess,sys,traceback
from pathlib import Path
ROOT=Path(__file__).resolve().parent
MANIFEST_SHA256='8cb8c6fb4e7d8aebebc8e5167b1b118ff37401ad6131b1821bb145216673e3e7';TEST_AUTHORITY_SHA256='b6646038ea4c52f85936aa6e28f7e62e172d6e058297b2da7aa5529ff22ebbd5'
TASKS=[f'{c}_s{s}_{a}' for c in ('t02','t04') for s in (42,43) for a in ('N','Z','C00','C10','C01','C11')]
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def emit(f,obj):f.write(json.dumps(obj,sort_keys=True)+'\n');f.flush();os.fsync(f.fileno())
def run(job):
 if not job or os.environ.get('CUDA_VISIBLE_DEVICES')!='':raise ValueError('CPU Slurm with hidden CUDA required')
 if sha(ROOT/'AUDIT_INPUTS.json')!=MANIFEST_SHA256 or sha(ROOT/'TEST_AUTHORITY_CPU_ONLY.json')!=TEST_AUTHORITY_SHA256:raise ValueError('audit input hash')
 inputs=json.loads((ROOT/'AUDIT_INPUTS.json').read_text())
 if set(inputs)!=set(TASKS):raise ValueError('row family')
 out=ROOT/('AUDIT_'+job);out.mkdir(exist_ok=False);input_root=ROOT/'RUN_INPUT';input_root.mkdir(exist_ok=False)
 failures=0
 with (out/'events.jsonl').open('x') as f:
  for task in TASKS:
   emit(f,{'event':'START','task':task});e=inputs[task];path=Path(e['path']);run_dir=input_root/task
   try:
    if sha(path)!=e['sha256']:raise ValueError('row spec hash')
    spec=json.loads(path.read_text())
    if spec.get('output_dir')!=str(run_dir) or spec.get('legacy_constructor_output_dir')!=str(run_dir/'legacy_worker') or spec.get('audit_only') is not True or spec.get('release')!='NONE':raise ValueError('row scope')
    run_dir.mkdir(exist_ok=False)
    cmd=[sys.executable,str(ROOT/'row.py'),task,str(path),str(ROOT/'TEST_AUTHORITY_CPU_ONLY.json'),str(out/(task+'.jsonl'))]
    with (out/(task+'.stdout')).open('x') as stdout,(out/(task+'.stderr')).open('x') as stderr:
     result=subprocess.run(cmd,stdout=stdout,stderr=stderr,check=False,timeout=600);stdout.flush();stderr.flush();os.fsync(stdout.fileno());os.fsync(stderr.fileno())
    try:
     logs=[json.loads(x) for x in (out/(task+'.jsonl')).read_text().splitlines()];passes=[x for x in logs if x.get('event')=='REPEAT_COMPARISON' and x.get('status')=='PASS_AUDIT_NOT_RELEASE'];parts=task.split('_');expected={f'B2_{parts[0]}_{parts[1]}_r{n}_{parts[2]}_off_splatfacto_vggt' for n in (0,1)};passed=len(passes)==2 and {x.get('task_id') for x in passes}==expected and logs[-1]=={'event':'END','status':'PASS_AUDIT_NOT_RELEASE'}
    except Exception:passed=False
    if result.returncode or not passed:failures+=1
    emit(f,{'event':'END_ROW','task':task,'returncode':result.returncode,'both_repeats_complete':passed})
   except BaseException as exc:
    failures+=1;parts=task.split('_');emit(f,{'event':'END_ROW','task':task,'status':'ERROR','type':type(exc).__name__,'error':str(exc),'traceback':traceback.format_exc(),'affected_repeats':[f'B2_{parts[0]}_{parts[1]}_r{n}_{parts[2]}_off_splatfacto_vggt' for n in (0,1)]})
  emit(f,{'event':'END','base_rows':24,'planned_repeat_checks':48,'failures':failures,'status':'AUDIT_ONLY_NOT_RELEASE'})
 return failures
if __name__=='__main__':sys.exit(bool(run(os.environ.get('SLURM_JOB_ID'))))
