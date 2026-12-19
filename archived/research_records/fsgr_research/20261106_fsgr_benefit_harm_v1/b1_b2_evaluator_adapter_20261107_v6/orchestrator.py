#!/usr/bin/env python3
"""Two-process prospective scoring: this immutable version is hard-blocked."""
import hashlib,json,os,subprocess,sys,traceback
from pathlib import Path
import adapter
BLOCKED=True
FLOAT_PY='/home/qzf7nj/.conda/envs/ns2/bin/python'
DREAM_PY='/scratch/qzf7nj/conda/envs/fsgr_dreamsim_recovery/bin/python'

def verify_float_journal(path, expected_sha, views, out):
    if adapter.sha(path)!=expected_sha:raise ValueError('float journal hash mismatch')
    records=[json.loads(line) for line in Path(path).read_text().splitlines()]
    if not records or records[0].get('event')!='START' or records[0].get('stage')!='float':raise ValueError('float start')
    if records[-1]!={'event':'END','status':'PASS'}:raise ValueError('float END')
    if sum(r.get('event')=='END' for r in records)!=1:raise ValueError('ambiguous END')
    starts=[r['id'] for r in records if r.get('event')=='FLOAT_VIEW_START']
    rows=[r['row'] for r in records if r.get('event')=='FLOAT_ROW']
    ids=[v['id'] for v in views]
    if len(ids)!=len(set(ids)) or starts!=ids or [r['id'] for r in rows]!=ids:raise ValueError('ordered view mismatch')
    if len(records)!=2+2*len(ids):raise ValueError('unexpected journal records')
    if [r.get('event') for r in records[1:-1]]!=['FLOAT_VIEW_START','FLOAT_ROW']*len(ids):raise ValueError('view event order')
    for row in rows:
        for kind in ('gt','pred'):
            item=row[kind]; raw=Path(item['path']);p=raw.resolve()
            if raw.is_symlink() or p.parent!=Path(out).resolve() or not p.is_file():raise ValueError('pair path')
            adapter.check_item(item)
    return rows

def offline_env():
    env=os.environ.copy()
    env.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',HF_DATASETS_OFFLINE='1')
    return env

def pipeline(spec_path, receipt_sha, out, run=subprocess.run):
    if BLOCKED:raise RuntimeError('NOT RELEASED: immutable v3 hard block')
    spec_path=Path(spec_path);raw=spec_path.read_bytes();spec=json.loads(raw)
    adapter.validate_metadata(spec)
    if adapter.sha(spec['files']['release_receipt']['path'])!=receipt_sha:raise ValueError('untrusted release receipt')
    if spec['interpreters']['float']['path']!=FLOAT_PY or spec['interpreters']['dreamsim']['path']!=DREAM_PY:raise ValueError('wrong interpreter')
    for item in spec['interpreters'].values():adapter.check_item(item)
    for item in spec['sources'].values():adapter.check_item(item)
    timeout=spec.get('worker_timeout_seconds')
    if type(timeout) is not int or not 1<=timeout<=86400:raise ValueError('missing bounded worker timeout')
    out=Path(out);out.mkdir(exist_ok=False)
    with (out/'orchestrator.jsonl').open('x') as log:
        try:
            for stage in ('float','dreamsim'):
                adapter.write_event(log,{'event':'STAGE_START','stage':stage})
                interpreter=spec['interpreters'][stage]['path']
                float_sha=adapter.sha(out/'float.jsonl') if stage=='dreamsim' else '-'
                if stage=='dreamsim':adapter.write_event(log,{'event':'FLOAT_JOURNAL_BINDING','sha256':float_sha})
                cmd=[interpreter,str(Path(__file__).resolve()),'worker',stage,str(spec_path.resolve()),str(out.resolve()),receipt_sha,float_sha]
                with (out/(stage+'.stdout')).open('x') as stdout, (out/(stage+'.stderr')).open('x') as stderr:
                    result=run(cmd,stdout=stdout,stderr=stderr,check=False,timeout=timeout,env=offline_env())
                    stdout.flush();os.fsync(stdout.fileno());stderr.flush();os.fsync(stderr.fileno())
                adapter.write_event(log,{'event':'STAGE_END','stage':stage,'returncode':result.returncode})
                if result.returncode:raise RuntimeError(stage+' worker failed')
            adapter.write_event(log,{'event':'END','status':'PASS'})
        except BaseException as exc:
            adapter.write_event(log,{'event':'END','status':'ERROR','type':type(exc).__name__,'error':str(exc),'traceback':traceback.format_exc()})
            raise

def worker(stage,spec_path,out,receipt_sha,float_sha):
    if BLOCKED:raise RuntimeError('NOT RELEASED: immutable v3 hard block')
    # Deny socket access in this worker process, in addition to offline cache flags.
    import socket
    def deny(*args,**kwargs):raise RuntimeError('network disabled for offline scoring')
    socket.socket=deny;socket.create_connection=deny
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
                rows=verify_float_journal(out/'float.jsonl',float_sha,views,out)
                adapter.score_dreamsim(spec,rows,emit)
                verify_float_journal(out/'float.jsonl',float_sha,views,out)
            else:raise ValueError('unknown worker')
            emit({'event':'END','status':'PASS'})
        except BaseException as exc:
            emit({'event':'END','status':'ERROR','type':type(exc).__name__,'error':str(exc),'traceback':traceback.format_exc()})
            raise

def main():
    if BLOCKED:raise SystemExit('NOT RELEASED: immutable v3 hard block')
    if len(sys.argv)==7 and sys.argv[1]=='worker':worker(*sys.argv[2:])
    else:raise SystemExit('no release command in v2')
if __name__=='__main__':main()
