import json,math,hashlib,statistics
from pathlib import Path
R=Path(__file__).resolve().parent
source=R.parents[1]/'attention_full_20261110_v1/ATTENTION_QUALITY_AUDIT_RETRY.json'
d=json.loads(source.read_text()); rows=[x for x in d['rows'] if x['status']=='PASS_VALIDATED_OUTPUT']
results=[];view_contrasts=[]
for row in rows:
 p=Path(row['output_dir'])/'intervention_events.jsonl'; events=[json.loads(x) for x in p.read_text().splitlines()]; failures=[];maxrel=0;maxstdrel=0
 for e in events:
  a=e['options']['aligned'];mean=a['threshold_mean'];std=a['threshold_std']
  if e['policy']!=row['policy']:failures.append([e['step'],'policy'])
  for name,v in e['options'].items():
   rel=abs(v['threshold_mean']-mean)/abs(mean);maxrel=max(maxrel,rel)
   if not math.isfinite(rel) or rel>1e-5+1e-12/abs(mean):failures.append([e['step'],'mean',name,rel])
  sd=abs(e['options']['permuted']['threshold_std']-std)/max(abs(std),1e-30);maxstdrel=max(maxstdrel,sd)
  if e['options']['uniform']['threshold_std']>1e-10:failures.append([e['step'],'uniform_std'])
  if a['candidate_difference_from_aligned']!=0:failures.append([e['step'],'aligned_mask'])
 steps=[e['step'] for e in events]
 active=[e['options'][row['policy']]['candidate_difference_from_aligned'] for e in events]
 results.append(dict(task_id=row['task_id'],event_count=len(events),first_step=min(steps),last_step=max(steps),unique_steps=len(set(steps)),max_relative_mean_gap=maxrel,max_relative_permutation_std_gap=maxstdrel,events_with_selected_candidate_change=sum(x>0 for x in active),selected_candidate_difference_min=min(active),selected_candidate_difference_max=max(active),failures=failures,log_sha256=hashlib.sha256(p.read_bytes()).hexdigest()))
lookup={(r['seed'],r['arm'],r['policy']):r for r in rows}
for seed in (42,43):
 for policy in ('aligned','permuted','uniform','error_only'):
  a=lookup.get((seed,'C00',policy));b=lookup.get((seed,'C11',policy))
  if not(a and b):continue
  aa={v['id']:v['metrics'] for v in a['per_view']};bb={v['id']:v['metrics'] for v in b['per_view']};assert aa.keys()==bb.keys()
  per=[dict(id=k,**{m:bb[k][m]-aa[k][m] for m in aa[k]}) for k in sorted(aa)]
  ds=[v['dreamsim'] for v in per]
  view_contrasts.append(dict(seed=seed,policy=policy,view_count=len(per),mean=sum(ds)/len(ds),median=statistics.median(ds),min=min(ds),max=max(ds),benefit_views=sum(x<0 for x in ds),harm_views=sum(x>0 for x in ds),benefit_over_005=sum(x<-.005 for x in ds),harm_over_005=sum(x>.005 for x in ds),per_view=per))
result=dict(status='PASS_RECORDED_SUMMARY_CHECKS' if all(not r['failures'] for r in results) else 'FAIL',source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),rows=results,contrasts=view_contrasts,limitations=['15 of 16 completed fits only; missing seed42 C11 aligned','Recorded means and std cannot reconstruct or independently verify full threshold histograms. Frozen threshold_options performs exact permutation-histogram checks at runtime; successful jobs support that check but logs lack threshold arrays.','Candidate differences do not identify actual clone/split ancestry or render regions.','All comparisons are discovery, one capture and two seeds; views are correlated, not independent replicates.','Per-view contrasts describe affected views, not causal feature localization.'])
(R/'AUDIT.json').write_text(json.dumps(result,indent=2))
lines=['# Full-history attention and per-view audit','',result['status'],'',f'{len(results)} completed fits; {sum(r["event_count"] for r in results)} logged growth events.','', '| Run | Events | Steps | Changed-candidate events | Max mean relative gap |','|---|---:|---|---:|---:|']
for r in results:lines.append(f'| {r["task_id"]} | {r["event_count"]} | {r["first_step"]}–{r["last_step"]} | {r["events_with_selected_candidate_change"]} | {r["max_relative_mean_gap"]:.3g} |')
lines+=['','## Per-view C11 minus C00 DreamSim','', 'Negative favors C11. These are paired view descriptions, not independent sample sizes.','', '| Seed | Policy | Mean | Median | Better / worse views | Better / worse beyond .005 |','|---|---|---:|---:|---|---|']
for r in view_contrasts:lines.append(f'| {r["seed"]} | {r["policy"]} | {r["mean"]:.5f} | {r["median"]:.5f} | {r["benefit_views"]} / {r["harm_views"]} | {r["benefit_over_005"]} / {r["harm_over_005"]} |')
lines+=['','## Limits','']+['- '+x for x in result['limitations']]
(R/'REPORT.md').write_text('\n'.join(lines)+'\n')
print(result['status']);print('\n'.join(lines[:8]));print('events',sum(r['event_count'] for r in results));print('max gap',max(r['max_relative_mean_gap'] for r in results))
