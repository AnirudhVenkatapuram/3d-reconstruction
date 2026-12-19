"""Draft post-training scoring contract; real scorers/integration not released."""
import json,math,os
from pathlib import Path

def run(step,expected_view_ids,score,output):
 if step!=29999:raise ValueError('score only the prescribed final step')
 ids=list(expected_view_ids)
 if not ids or len(set(ids))!=len(ids):raise ValueError('expected views must be nonempty unique')
 rows=score()
 if len(rows)!=len(ids) or {r['id'] for r in rows}!=set(ids):raise ValueError('missing, duplicate or unexpected view')
 vals=[]
 for row in rows:
  value=row.get('metrics',{}).get('dreamsim')
  if isinstance(value,bool) or not isinstance(value,(int,float)) or not math.isfinite(value):raise ValueError('invalid per-view DreamSim')
  vals.append(float(value))
 # Prospective draft convention: ceil(20% of views), ties retained as values.
 k=max(1,math.ceil(len(vals)*.2));out={'step':step,'dreamsim_variant':'open_clip_vitb32','view_count':len(vals),'dreamsim_mean':sum(vals)/len(vals),'worst_20_percent_view_count':k,'worst_20_percent_dreamsim_mean':sum(sorted(vals,reverse=True)[:k])/k,'rows':rows,'status':'CANDIDATE_REQUIRES_VALIDATED_SCORER'}
 with Path(output).open('x') as f:json.dump(out,f,sort_keys=True,indent=2,allow_nan=False);f.write('\n');f.flush();os.fsync(f.fileno())
 return out
