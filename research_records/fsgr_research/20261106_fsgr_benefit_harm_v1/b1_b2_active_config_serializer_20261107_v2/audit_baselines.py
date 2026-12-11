"""Read and hash only 24 paused-config records; no trainer/model setup."""
import hashlib,json
from pathlib import Path
from compare import canonical,fields
BASE=Path(__file__).resolve().parent.parent
RECEIPT=BASE/'b1_master_20261107_v2/FULL_CONFIG_RECEIPT_22617004.json'
RECEIPT_SHA='2779a2dda687a5a57cbb3e5c5424f27651e4a9381a298b432875d8f896acbb8c'
JOURNALS=BASE/'b1_b2_full_config_audit_20261107_v1/AUDIT_22617004'
def sha(x):return hashlib.sha256(x).hexdigest()
def audit():
    raw=RECEIPT.read_bytes()
    if sha(raw)!=RECEIPT_SHA:raise ValueError('receipt hash')
    r=json.loads(raw);expected={f'{capture}_s{seed}_{arm}' for capture in ('t02','t04') for seed in (42,43) for arm in ('N','Z','C00','C10','C01','C11')}
    if r.get('job_id')!='22617004' or r.get('status')!='PASS' or len(r['rows'])!=24 or {x['task_id'] for x in r['rows']}!=expected:raise ValueError('row family')
    for row in r['rows']:
        if row['returncode']!=0 or row['status']!='PASS':raise ValueError('row status')
        raw=(JOURNALS/(row['task_id']+'.jsonl')).read_bytes()
        if sha(raw)!=row['journal_sha256']:raise ValueError('journal hash')
        full=[x for x in map(json.loads,raw.splitlines()) if x.get('event')=='FULL_CONFIG' and x.get('status')=='PASS']
        if len(full)!=1 or full[0]['sha256']!=row['config_sha256'] or sha(canonical(full[0]['canonical']))!=row['config_sha256']:raise ValueError('canonical hash')
        f=fields(full[0]['canonical'])
        if f['_target'].get('target_local_qualname')!='prepare.<locals>.B2PausedTrainer' or f['output_dir'].get('kind')!='path':raise ValueError('baseline fields')
    return {'status':'24_BASELINES_VERIFIED_NOT_RELEASE','rows':len(expected)}
if __name__=='__main__':print(json.dumps(audit()))
