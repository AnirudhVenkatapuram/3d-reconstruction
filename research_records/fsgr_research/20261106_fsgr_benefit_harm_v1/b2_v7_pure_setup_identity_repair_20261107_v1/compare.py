#!/usr/bin/env python3
"""Strict canonical paused-to-active comparison; no training or execution release."""
import copy,hashlib,json,sys
from pathlib import Path

ALLOWED={'_target','output_dir'}
def digest(data):return hashlib.sha256(data).hexdigest()
def canonical(value):return json.dumps(value,sort_keys=True,separators=(',',':'),ensure_ascii=True,allow_nan=False).encode('ascii')
def fields(obj):
    if not isinstance(obj,dict) or obj.get('kind')!='dataclass' or obj.get('class')!='nerfstudio.engine.trainer.TrainerConfig':raise ValueError('unexpected top-level config')
    f=obj.get('fields')
    if not isinstance(f,list) or any(not isinstance(x,list) or len(x)!=2 or not isinstance(x[0],str) for x in f):raise ValueError('invalid fields')
    names=[x[0] for x in f]
    if len(set(names))!=len(names):raise ValueError('duplicate fields')
    return dict(f)
def compare(paused,active,replacements):
    p=fields(paused); a=fields(active)
    if set(replacements)!=ALLOWED:raise ValueError('both replacements require exact frozen expected values')
    patched=copy.deepcopy(paused)
    for name in ALLOWED:
        r=replacements[name]
        if set(r)!={'before','after'} or p.get(name)!=r['before'] or a.get(name)!=r['after'] or r['before']==r['after']:
            raise ValueError('replacement mismatch: '+name)
        for entry in patched['fields']:
            if entry[0]==name:entry[1]=copy.deepcopy(r['after'])
    if canonical(patched)!=canonical(active):raise ValueError('unexpected config difference')
    return {'status':'MATCH_NOT_RELEASE','paused_sha256':digest(canonical(paused)),'active_sha256':digest(canonical(active)),'replacements':sorted(ALLOWED)}
def main():
    # Immutable independent receipt hash and both authorized after-values required.
    contract=json.loads(Path(sys.argv[1]).read_text()); receipt_path=Path(contract['receipt_path']); raw=receipt_path.read_bytes()
    if digest(raw)!=contract['receipt_sha256']:raise ValueError('receipt hash')
    receipt=json.loads(raw); matches=[r for r in receipt['rows'] if r['task_id']==contract['task_id'] and r['status']=='PASS' and r['returncode']==0]
    if receipt.get('job_id')!='22617004' or receipt.get('status')!='PASS' or len(matches)!=1:raise ValueError('receipt/task')
    journal=Path(contract['journal_path']); raw=journal.read_bytes()
    if digest(raw)!=matches[0]['journal_sha256']:raise ValueError('journal hash')
    records=[json.loads(l) for l in raw.splitlines()]; full=[x for x in records if x.get('event')=='FULL_CONFIG' and x.get('status')=='PASS']
    if len(full)!=1 or full[0]['sha256']!=matches[0]['config_sha256'] or digest(canonical(full[0]['canonical']))!=matches[0]['config_sha256']:raise ValueError('baseline config hash')
    active=json.loads(Path(contract['active_config_path']).read_text())
    print(json.dumps(compare(full[0]['canonical'],active,contract['replacements']),indent=2))
if __name__=='__main__':main()
