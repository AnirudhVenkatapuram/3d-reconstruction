import json,torch
from pathlib import Path
records=[]
for p in Path('/scratch/qzf7nj/wriva/fsgr_research/20261116_mechanism_probes_v1').glob('*/growth_state_*.pt'):
 d=torch.load(p,map_location='cpu',weights_only=True);g=d['grad2d'];obs=d['observed'];options=d['thresholds'];masks={k:(g>t)&obs for k,t in options.items()};metrics={}
 for k,t in options.items():
  margin=((g-t).abs()/t.clamp_min(1e-30))[obs];mask=masks[k];ref=masks['aligned'];union=(mask|ref).sum()
  metrics[k]=dict(near_threshold_fraction=float((margin<=.05).float().mean()),candidate_fraction=float(mask[obs].float().mean()),symmetric_difference=int((mask^ref).sum()),jaccard=1. if int(union)==0 else float((mask&ref).sum()/union))
 records.append(dict(arm=p.parent.name,step=d['step'],observed=int(obs.sum()),metrics=metrics))
if len(records)!=2:raise RuntimeError('need both probe states; no partial success')
out=Path(__file__).resolve().parent/'MEASUREMENTS.json'
with out.open('x') as f:json.dump(dict(status='DESCRIPTIVE_COMMON_STATE_POLICY_DIAGNOSTIC',records=records,limits='No heldout causal quality effect or spatial-error/lineage claim.'),f,indent=2)
