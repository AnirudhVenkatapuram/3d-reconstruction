"""Slurm-only sequential 24-row draft audit; no setup, fitting or release."""
import hashlib,json,os,subprocess,sys,traceback
from pathlib import Path
ROOT=Path(__file__).resolve().parent
MANIFEST_SHA256='bba3df9dd6d091fa3add7369831cb5107d31edac5514ed018822f5525e795485'  # Independent pin of prospective audit inputs; no scientific authority.
TASKS=['t02_s42_N', 't02_s42_Z', 't02_s43_N', 't02_s43_Z', 't04_s42_N', 't04_s42_Z', 't04_s43_N', 't04_s43_Z']
def emit(f,obj):f.write(json.dumps(obj,sort_keys=True)+'\n');f.flush();os.fsync(f.fileno())
def run(job,runner=subprocess.run):
    if not job or os.environ.get('CUDA_VISIBLE_DEVICES')!='':raise ValueError('CPU Slurm and hidden CUDA required')
    if MANIFEST_SHA256 is None:raise RuntimeError('NOT READY: no independently frozen audit input matrix')
    manifest=ROOT/'AUDIT_INPUTS.json';raw=manifest.read_bytes()
    if hashlib.sha256(raw).hexdigest()!=MANIFEST_SHA256:raise ValueError('audit matrix hash')
    inputs=json.loads(raw)
    if set(inputs)!=set(TASKS):raise ValueError('audit matrix row family')
    out=ROOT/('AUDIT_'+job);out.mkdir(exist_ok=False)
    input_root=ROOT/'RUN_INPUT';input_root.mkdir(exist_ok=False)
    failures=0
    with (out/'events.jsonl').open('x') as f:
        for task in TASKS:
            emit(f,{'event':'START','task':task})
            entry=inputs[task];spec_path=Path(entry['path']);expected=entry['sha256']
            cmd=[sys.executable,str(ROOT/'row.py'),task,str(spec_path),str(out/'prospective_output'/task),str(out/(task+'.jsonl'))]
            try:
                raw=spec_path.read_bytes()
                if hashlib.sha256(raw).hexdigest()!=expected:raise ValueError('row spec hash')
                spec=json.loads(raw);rundir=input_root/task
                if spec.get('output_dir')!=str(rundir) or spec.get('legacy_constructor_output_dir')!=str(rundir/'legacy_worker') or spec.get('audit_only') is not True or spec.get('release')!='NONE':raise ValueError('row output/scope')
                rundir.mkdir(exist_ok=False)
                with (out/(task+'.stdout')).open('x') as stdout,(out/(task+'.stderr')).open('x') as stderr:
                    result=runner(cmd,stdout=stdout,stderr=stderr,check=False,timeout=600)
                    stdout.flush();stderr.flush();os.fsync(stdout.fileno());os.fsync(stderr.fileno())
                try:
                    records=[json.loads(x) for x in (out/(task+'.jsonl')).read_text().splitlines()]
                    passed=bool(records) and records[-1]=={'event':'END','status':'PASS_AUDIT_NOT_RELEASE'}
                except Exception:passed=False
                if result.returncode or not passed:failures+=1
                emit(f,{'event':'END_ROW','task':task,'returncode':result.returncode,'journal_complete':passed})
            except BaseException as exc:
                failures+=1;emit(f,{'event':'END_ROW','task':task,'status':'ERROR','type':type(exc).__name__,'error':str(exc),'traceback':traceback.format_exc()})
        emit(f,{'event':'END','rows':len(TASKS),'failures':failures,'status':'DRAFT_ONLY'})
    return failures
if __name__=='__main__':sys.exit(bool(run(os.environ.get('SLURM_JOB_ID'))))
