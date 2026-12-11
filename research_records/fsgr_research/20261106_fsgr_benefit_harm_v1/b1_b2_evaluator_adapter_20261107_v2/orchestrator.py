#!/usr/bin/env python3
"""Two-process prospective scoring: this immutable version is hard-blocked."""
import hashlib,json,os,subprocess,sys,traceback
from pathlib import Path
import adapter
BLOCKED=True
FLOAT_PY='/home/qzf7nj/.conda/envs/ns2/bin/python'
DREAM_PY='/scratch/qzf7nj/conda/envs/fsgr_dreamsim_recovery/bin/python'

def pipeline(spec_path, receipt_sha, out, run=subprocess.run):
    if BLOCKED:raise RuntimeError('NOT RELEASED: immutable v2 hard block')
    spec_path=Path(spec_path);raw=spec_path.read_bytes();spec=json.loads(raw)
    adapter.validate_metadata(spec)
    if adapter.sha(spec['files']['release_receipt']['path'])!=receipt_sha:raise ValueError('untrusted release receipt')
    if spec['interpreters']['float']['path']!=FLOAT_PY or spec['interpreters']['dreamsim']['path']!=DREAM_PY:raise ValueError('wrong interpreter')
    for item in spec['interpreters'].values():adapter.check_item(item)
    for item in spec['sources'].values():adapter.check_item(item)
    out=Path(out);out.mkdir(exist_ok=False)
    with (out/'orchestrator.jsonl').open('x') as log:
        try:
            for stage in ('float','dreamsim'):
                adapter.write_event(log,{'event':'STAGE_START','stage':stage})
                interpreter=spec['interpreters'][stage]['path']
                cmd=[interpreter,str(Path(__file__).resolve()),'worker',stage,str(spec_path.resolve()),str(out.resolve()),receipt_sha]
                with (out/(stage+'.stdout')).open('x') as stdout, (out/(stage+'.stderr')).open('x') as stderr:
                    result=run(cmd,stdout=stdout,stderr=stderr,check=False)
                    stdout.flush();os.fsync(stdout.fileno());stderr.flush();os.fsync(stderr.fileno())
                adapter.write_event(log,{'event':'STAGE_END','stage':stage,'returncode':result.returncode})
                if result.returncode:raise RuntimeError(stage+' worker failed')
            adapter.write_event(log,{'event':'END','status':'PASS'})
        except BaseException as exc:
            adapter.write_event(log,{'event':'END','status':'ERROR','type':type(exc).__name__,'error':str(exc),'traceback':traceback.format_exc()})
            raise

def worker(stage,spec_path,out,receipt_sha):
    if BLOCKED:raise RuntimeError('NOT RELEASED: immutable v2 hard block')
    raw=Path(spec_path).read_bytes();spec=json.loads(raw);spec['spec_sha256']=hashlib.sha256(raw).hexdigest()
    if adapter.sha(spec['files']['release_receipt']['path'])!=receipt_sha:raise ValueError('untrusted release receipt')
    out=Path(out)
    with (out/(stage+'.jsonl')).open('x') as log:
        def emit(record):adapter.write_event(log,record)
        try:
            emit({'event':'START','stage':stage,'spec_sha256':spec['spec_sha256']})
            views=adapter.preflight(spec,stage)
            if stage=='float':adapter.render_float_metrics(spec,views,out,emit)
            elif stage=='dreamsim':
                rows=[json.loads(x)['row'] for x in (out/'float.jsonl').read_text().splitlines() if json.loads(x).get('event')=='FLOAT_ROW']
                if len(rows)!=len(views) or {r['id'] for r in rows}!={v['id'] for v in views}:raise ValueError('incomplete float rows')
                adapter.score_dreamsim(spec,rows,emit)
            else:raise ValueError('unknown worker')
            emit({'event':'END','status':'PASS'})
        except BaseException as exc:
            emit({'event':'END','status':'ERROR','type':type(exc).__name__,'error':str(exc),'traceback':traceback.format_exc()})
            raise

def main():
    if BLOCKED:raise SystemExit('NOT RELEASED: immutable v2 hard block')
    if len(sys.argv)==6 and sys.argv[1]=='worker':worker(*sys.argv[2:])
    else:raise SystemExit('no release command in v2')
if __name__=='__main__':main()
