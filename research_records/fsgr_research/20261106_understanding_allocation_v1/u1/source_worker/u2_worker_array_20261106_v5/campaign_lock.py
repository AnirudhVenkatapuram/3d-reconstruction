"""Draft full task source/input lock builder; does not hash large files or submit."""
import json
from pathlib import Path
from campaign_worker import task_row
from audited_sources import load_audited_sources,RECEIPT,RECEIPT_SHA,TOKEN_RECEIPT,TOKEN_SHA
from pinned_driver import sha

def _add(table,path,digest):
    key=str(Path(path).resolve())
    if key in table and table[key]!=digest:raise RuntimeError('conflicting input pins: '+key)
    table[key]=digest

def draft_task_lock(row):
    if row!=task_row(row.get('capture'),row.get('seed'),row.get('repeat'),row.get('arm')):raise RuntimeError('task identity changed')
    sources=load_audited_sources(row['capture']);plan_path=Path(row['source_plan']);plan=json.loads(plan_path.read_text());prefix=Path(row['prefixdir']);meta_path=prefix/'paired_prefix.json';meta=json.loads(meta_path.read_text())
    if sha(plan_path)!=row['source_plan_sha256'] or sha(meta_path)!=row['prefix_metadata_sha256']:raise RuntimeError('source plan or prefix metadata changed')
    lock={'sources':{},'inputs':{}};source_root=plan_path.parent/'source'
    for rel,digest in plan['source_sha256'].items():_add(lock['sources'],source_root/rel,digest)
    # Candidate source hashes are draft only until the master freezes this lock.
    candidate=Path(__file__).resolve().parent
    for p in candidate.glob('*.py'):_add(lock['sources'],p,sha(p))
    _add(lock['inputs'],plan_path,row['source_plan_sha256']);_add(lock['inputs'],meta_path,row['prefix_metadata_sha256'])
    _add(lock['inputs'],meta['checkpoint'],meta['checkpoint_sha256']);_add(lock['inputs'],prefix/'sidecar.pt',meta['sidecar_sha256'])
    init=plan['initializations'][str(row['seed'])];_add(lock['inputs'],init,plan['input_sha256'][init])
    _add(lock['inputs'],RECEIPT,RECEIPT_SHA);_add(lock['inputs'],TOKEN_RECEIPT,TOKEN_SHA)
    for fname in ('config.json','model.safetensors'):
        p=(sources['teacher_checkpoint']/fname).resolve();teacher=json.loads(RECEIPT.read_text())['teacher'][str(p)];_add(lock['inputs'],p,teacher['expected'])
    attention=sources['attention_dir'];ap=json.loads((attention/'provenance.json').read_text());_add(lock['inputs'],attention/'provenance.json',sources['provenance_sha'])
    for name,digest in ap['cache_sha256'].items():_add(lock['inputs'],attention/name,digest)
    token=sources['feature_cache_dir'];tp=json.loads((token/'provenance.json').read_text());_add(lock['inputs'],token/'provenance.json',sha(token/'provenance.json'))
    for name,digest in tp['cache_sha256'].items():_add(lock['inputs'],token/name,digest)
    att_plan=attention.parent/'PLAN.json';att=json.loads(att_plan.read_text());_add(lock['inputs'],att_plan,sources['plan_sha']);pack=Path(att['pack']);_add(lock['inputs'],pack/'transforms.json',att['transforms_sha256'])
    for name,digest in att['input_sha256'].items():_add(lock['inputs'],pack/name,digest)
    return lock


def claim_planned_output(row,frozen_lock_path,expected_lock_sha256):
    """Claim only a pinned matching row; intended for CPU Slurm bookkeeping."""
    from task_receipts import claim
    frozen_path=Path(frozen_lock_path)
    if sha(frozen_path)!=expected_lock_sha256:raise RuntimeError('frozen lock hash mismatch')
    frozen=json.loads(frozen_path.read_text())
    if frozen!=draft_task_lock(row):raise RuntimeError('draft/source/inputs differ from frozen task lock')
    output=Path(row['output_dir'])
    if output.name!=row['task_id']:raise RuntimeError('task output identity mismatch')
    return claim(output.parent,row['task_id'],frozen)
