import json,os,subprocess,torch
from pathlib import Path
R=Path(__file__).resolve().parent;arms=('Z','C00','C10','C11','CS');results={};raw={}; errors=[]
for arm in arms:
 p=R/'runs'/arm/'tensors.pt';events=R/'runs'/arm/'events.jsonl'
 if not p.exists() or not events.exists():errors.append(arm+': missing tensor or event');continue
 records=[json.loads(x) for x in events.read_text().splitlines()]
 if not any(x.get('event')=='END' and x.get('status')=='COMPLETE_DIAGNOSTIC' for x in records):errors.append(arm+': no end event');continue
 raw[arm]=torch.load(p,map_location='cpu',weights_only=True)
for left,right in (('Z','C00'),('C10','C11'),('C10','CS'),('C11','CS')):
 key=left+' vs '+right;results[key]={}
 if left not in raw or right not in raw:continue
 for name in ('means','scales','quats','opacities','features_dc'):
  results[key][name]={}
  for kind in ('gradient','updated_parameter'):
   a=raw[left][name][kind].double().flatten();b=raw[right][name][kind].double().flatten()
   if a.shape!=b.shape or not torch.isfinite(a).all() or not torch.isfinite(b).all():errors.append(key+' '+name+' '+kind+' invalid');continue
   d=(a-b).abs(); na=torch.linalg.vector_norm(a);nb=torch.linalg.vector_norm(b)
   cosine=float(torch.dot(a,b)/(na*nb)) if na>0 and nb>0 else (1. if na==0 and nb==0 else None)
   results[key][name][kind]={'max_abs_diff':float(d.max()),'mean_abs_diff':float(d.mean()),'cosine_similarity':cosine,'passed_max_abs_1e-4':bool(d.max()<1e-4)}
checks=[v['passed_max_abs_1e-4'] for p in results.values() for group in p.values() for v in group.values()]
status='PASS_ALL_REQUESTED_PAIRS' if not errors and len(checks)==40 and all(checks) else 'FAIL_OR_INCOMPLETE'
obj={'status':status,'threshold':1e-4,'comparisons':results,'errors':errors,'accounting':subprocess.run(['sacct','-X','-j',os.environ['PARITY_ARRAY_ID'],'--format=JobID,State,ExitCode,Elapsed','--parsable2'],capture_output=True,text=True).stdout,'limitations':['independent GPU executions, not a paired single-graph intervention','feature_dc corresponds to sh0','apparent differences may have multiple causes; no hook attribution without targeted diagnosis']}
with (R/'RECEIPT.json').open('x') as f:json.dump(obj,f,indent=2,sort_keys=True,allow_nan=False);f.write('\n');f.flush();os.fsync(f.fileno())
