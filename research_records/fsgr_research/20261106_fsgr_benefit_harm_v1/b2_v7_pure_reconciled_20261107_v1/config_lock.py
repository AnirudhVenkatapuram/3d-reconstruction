"""Pre-setup candidate; missing authority is a permanent hard stop in v1."""
import hashlib,json
from pathlib import Path
import canonical_config
from compare import compare,canonical

# An independently reviewed future version must supply a true trust anchor.
AUTHORITY_SHA256=None
PAUSED_RECEIPT_SHA256='2779a2dda687a5a57cbb3e5c5424f27651e4a9381a298b432875d8f896acbb8c'
def sha(data):return hashlib.sha256(data).hexdigest()
def read_pinned(path, expected):
    raw=Path(path).read_bytes()
    if not isinstance(expected,str) or len(expected)!=64 or sha(raw)!=expected:raise ValueError('pinned file hash mismatch')
    return json.loads(raw)
def verify_live_config(config,spec):
    if AUTHORITY_SHA256 is None:raise RuntimeError('NOT RELEASED: no independent authority hash')
    authority=read_pinned(spec['config_authority_path'],AUTHORITY_SHA256)
    if authority.get('status')!='CONFIG_COMPARISON_AUTHORIZED':raise ValueError('untrusted config authority')
    task=f"{spec['capture']}_s{spec['seed']}_{spec['arm']}"
    authrow=authority.get('rows',{}).get(spec['task_id'])
    if not isinstance(authrow,dict):raise ValueError('missing row authority')
    contract=read_pinned(spec['config_contract_path'],authrow.get('contract_sha256'))
    if contract.get('task_id')!=task or contract.get('scientific_task_id')!=spec['task_id'] or contract.get('receipt_sha256')!=PAUSED_RECEIPT_SHA256:raise ValueError('contract row/receipt')
    receipt=read_pinned(contract['receipt_path'],PAUSED_RECEIPT_SHA256)
    rows=receipt.get('rows',[])
    expected={f'{capture}_s{seed}_{arm}' for capture in ('t02','t04') for seed in (42,43) for arm in ('N','Z','C00','C10','C01','C11')}
    if receipt.get('status')!='PASS' or receipt.get('job_id')!='22617004' or len(rows)!=24 or {r['task_id'] for r in rows}!=expected or any(r.get('status')!='PASS' or r.get('returncode')!=0 for r in rows):raise ValueError('incomplete paused receipt')
    row=next(r for r in rows if r['task_id']==task)
    if row.get('status')!='PASS' or row.get('returncode')!=0:raise ValueError('paused row failed')
    journal=Path(contract['journal_path']).read_bytes()
    if sha(journal)!=row['journal_sha256']:raise ValueError('paused journal hash')
    full=[x for x in map(json.loads,journal.splitlines()) if x.get('event')=='FULL_CONFIG' and x.get('status')=='PASS']
    if len(full)!=1 or full[0]['sha256']!=row['config_sha256'] or sha(canonical(full[0]['canonical']))!=row['config_sha256']:raise ValueError('paused config hash')
    if str(config.output_dir)!=str(Path(spec['setup_output_dir']).resolve()):raise ValueError('setup output mismatch')
    source_spec=canonical_config.SPEC_PATH.resolve()
    source_pin=spec.get('source_and_input_sha256',{}).get(str(source_spec))
    with canonical_config.source_authority(source_pin):
        actual=canonical_config.canonical(config)
    result=compare(full[0]['canonical'],actual,contract['replacements'])
    if result['active_sha256']!=authrow.get('active_config_sha256'):raise ValueError('active config not independently pinned')
    return result
