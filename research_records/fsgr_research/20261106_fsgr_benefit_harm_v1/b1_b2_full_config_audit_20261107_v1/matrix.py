"""24-process CPU Slurm audit; durable partials, never submits jobs."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys


def append(stream,event):
    stream.write(json.dumps(event,sort_keys=True,allow_nan=False)+'\n');stream.flush();os.fsync(stream.fileno())


def collect(spec_path,job_dir,env,*,runner=subprocess.run):
    """Keep one per-row event even for failures, timeouts and empty journals."""
    script=Path(__file__).resolve().parent/'row.py';records=[]
    with (job_dir/'MATRIX_EVENTS.jsonl').open('x') as out:
        append(out,{'event':'START','spec_sha256':hashlib.sha256(Path(spec_path).read_bytes()).hexdigest()})
        for cap in ('t02','t04'):
            for seed in (42,43):
                for arm in ('N','Z','C00','C10','C01','C11'):
                    tid=f'{cap}_s{seed}_{arm}';journal=job_dir/(tid+'.jsonl')
                    stdout_path=job_dir/(tid+'.stdout');stderr_path=job_dir/(tid+'.stderr')
                    cmd=[sys.executable,str(script),'--spec',str(spec_path),'--out',str(journal),
                         '--capture',cap,'--seed',str(seed),'--arm',arm]
                    append(out,{'event':'ROW_START','task_id':tid,'journal':str(journal)})
                    record={'task_id':tid,'capture':cap,'seed':seed,'arm':arm,'journal':str(journal),
                            'stdout_path':str(stdout_path),'stderr_path':str(stderr_path)}
                    with stdout_path.open('x') as stdout,stderr_path.open('x') as stderr:
                        try:
                            proc=runner(cmd,env=env,text=True,stdout=stdout,stderr=stderr,timeout=300)
                            record['returncode']=proc.returncode
                        except subprocess.TimeoutExpired as exc:record['exception']=repr(exc)
                        except Exception as exc:record['exception']=repr(exc)
                        stdout.flush();os.fsync(stdout.fileno());stderr.flush();os.fsync(stderr.fileno())
                    record['stdout_sha256']=hashlib.sha256(stdout_path.read_bytes()).hexdigest()
                    record['stderr_sha256']=hashlib.sha256(stderr_path.read_bytes()).hexdigest()
                    if journal.is_file():
                        raw=journal.read_bytes();record['journal_sha256']=hashlib.sha256(raw).hexdigest()
                        try:
                            events=[json.loads(line) for line in raw.decode('utf-8').splitlines()]
                            record['journal_end']=events[-1] if events else None
                        except Exception as exc:record['journal_read_error']=repr(exc)
                    append(out,{'event':'ROW_END',**record});records.append(record)
        passed=len(records)==24 and all(r.get('returncode')==0 and
                    (r.get('journal_end') or {}).get('status')=='PASS' for r in records)
        append(out,{'event':'END','status':'PASS' if passed else 'FAIL','rows':len(records),
                    'release_authority':False})
    return passed


def main():
    if len(sys.argv)!=2:raise SystemExit('usage: matrix.py SPEC_JSON')
    if os.environ.get('CUDA_VISIBLE_DEVICES')!='' or not os.environ.get('SLURM_JOB_ID'):
        raise SystemExit('CPU Slurm allocation with CUDA hidden required')
    job_id=os.environ['SLURM_JOB_ID']
    if not job_id.isdecimal():raise SystemExit('invalid Slurm job id')
    output=Path(__file__).resolve().parent/('AUDIT_'+job_id)
    output.mkdir(mode=0o700,exist_ok=False)
    passed=collect(Path(sys.argv[1]),output,dict(os.environ,CUDA_VISIBLE_DEVICES=''))
    print(json.dumps({'status':'PASS' if passed else 'FAIL','job_id':job_id,'output':str(output)}))
    if not passed:raise SystemExit(1)


if __name__=='__main__':main()
