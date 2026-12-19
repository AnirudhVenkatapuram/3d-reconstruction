import hashlib,json,sys
from pathlib import Path
base=Path('/sfs/gpfs/tardis/home/qzf7nj/nerf/local_artifacts/fsgr_research/20261106_understanding_allocation_v1')
sys.path.insert(0,str(base/'u1/source_worker/eight_arm_worker_v1'))
from campaign_worker import task_row,all_rows
from campaign_lock import draft_task_lock
out=base/'u1/discovery_lock_draft_v1'
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
locks={}
for c in ('t02','t04'):
 for seed in (42,43):
  path=out/f'{c}-{seed}.json'
  with path.open('x') as f:json.dump(draft_task_lock(task_row(c,seed,0,'N')),f,sort_keys=True,indent=2);f.write('\n')
  locks[f'{c}-{seed}']={'path':str(path),'sha256':digest(path)}
rows=all_rows()
planned=[json.loads(s) for s in (base/'PLANNED_TASKS.jsonl').read_text().splitlines()]
assert [r['task_id'] for r in rows]==[r['task_id'] for r in planned if r['phase']=='U2']
for r in rows:r['draft_lock']=locks[f"{r['capture']}-{r['seed']}"]
manifest={'status':'DRAFT_NOT_FROZEN_NOT_RELEASED','provenance':'expected hashes from prior audited receipts, not a new full-byte rehash','renderer_exposure':'discovery fitting views only, actual runner enforcement requires correctness','teacher_context':'original maps declare four fitting views; matched-GT teacher must be runtime checked','calibration_exposure':'WRIVA supplied pose upstream RGB exposure not independently audited; do not conflate historical Paper 1 VGGT calibration','excluded':'derived paired-growth guide hashes not audited; original attention input records used','entries':rows}
with (out/'DISCOVERY_ROWS_DRAFT.json').open('x') as f:json.dump(manifest,f,sort_keys=True,indent=2);f.write('\n')
print('DRAFT_LOCKS=4 U2_ROWS=64; no frozen child spec or release')
