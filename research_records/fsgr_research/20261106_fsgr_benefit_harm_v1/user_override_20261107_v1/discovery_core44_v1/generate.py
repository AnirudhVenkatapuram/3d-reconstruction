import hashlib,json
from pathlib import Path
R=Path(__file__).resolve().parent; old=R.parent/'discovery_draft_v2_scratch/DRAFT_MATRIX.json';m=json.loads(old.read_text()); allrows=m['rows']
core=[r for r in allrows if (r['repeat']==0 and (r['context']=='off' or (r['context']=='aligned' and r['arm'] in ('C00','C10','C11','CS')))) or (r['repeat']==1 and r['seed']==42 and r['context']=='off' and r['arm'] in ('N','C00'))]
ids={r['task_id'] for r in core}; secondary=[r for r in allrows if r['task_id'] not in ids]
assert len(core)==44 and len(secondary)==52
root=Path('/scratch/qzf7nj/wriva/fsgr_research/20261107_merged_discovery_core44_v1/results')
for label,rows in [('core',core),('secondary',secondary)]:
 result=[]
 for i,row in enumerate(rows):
  r=dict(row,index=i,output_dir=str(root/label/row['task_id']));result.append(r)
 spec=dict(m,status='DRAFT_NOT_RELEASED',rows=result,wave=label,original_matrix_sha256=hashlib.sha256(old.read_bytes()).hexdigest(),scope='44 core and 52 supplemental; no scientific release',concurrency=16)
 with (R/(label.upper()+'_MATRIX.json')).open('x') as f:json.dump(spec,f,indent=2,sort_keys=True);f.write('\n')
