"""CPU Slurm-only 40-row B3 candidate configuration audit; no launch."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys


def collect(spec_path,env,job_id,*,runner=subprocess.run):
    rows=[];script=Path(__file__).resolve().parent/'row.py'
    for capture in ('t02','t04'):
        for seed in (42,43):
            for arm in ('C00','C10','C01','C11','CS'):
                for context in ('aligned','shifted'):
                    cmd=[sys.executable,str(script),'--spec',str(spec_path),'--capture',capture,
                         '--seed',str(seed),'--arm',arm,'--context',context]
                    record={'capture':capture,'seed':seed,'arm':arm,'context':context}
                    try:
                        process=runner(cmd,env=env,text=True,capture_output=True,timeout=300)
                        record.update(returncode=process.returncode,stdout=process.stdout,stderr=process.stderr)
                        payloads=[line[len('B3_CONFIG_AUDIT_JSON='):] for line in process.stdout.splitlines()
                                  if line.startswith('B3_CONFIG_AUDIT_JSON=')]
                        if len(payloads)==1:record['result']=json.loads(payloads[0])
                    except subprocess.TimeoutExpired as exc:
                        def text(value):return value.decode(errors='replace') if isinstance(value,bytes) else value
                        record.update(exception=repr(exc),stdout=text(exc.stdout),stderr=text(exc.stderr))
                    except Exception as exc:record['exception']=repr(exc)
                    rows.append(record)
    return {'job_id':job_id,'spec_sha256':hashlib.sha256(Path(spec_path).read_bytes()).hexdigest(),
            'rows':rows,'status':'PASS' if len(rows)==40 and all(r.get('returncode')==0 and
                r.get('result',{}).get('status')=='PASS' for r in rows) else 'FAIL',
            'scope':'CPU config and synthetic strategy/route selector only; no model setup, restore, GPU or fitting'}


def main():
    if len(sys.argv)!=3:raise SystemExit('usage: matrix.py SPEC_JSON NEW_OUTPUT_JSON')
    if os.environ.get('CUDA_VISIBLE_DEVICES')!='' or not os.environ.get('SLURM_JOB_ID'):
        raise SystemExit('CPU Slurm allocation with CUDA hidden required')
    spec_path,output=map(Path,sys.argv[1:]);env=dict(os.environ,CUDA_VISIBLE_DEVICES='')
    result=collect(spec_path,env,os.environ['SLURM_JOB_ID'])
    with output.open('x') as f:json.dump(result,f,indent=2);f.write('\n')
    print(json.dumps({'status':result['status'],'rows':len(result['rows']),'output':str(output)}))
    if result['status']!='PASS':raise SystemExit(1)


if __name__=='__main__':main()
