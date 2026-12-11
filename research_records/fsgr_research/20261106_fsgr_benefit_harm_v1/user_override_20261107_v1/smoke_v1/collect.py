"""Collect all smoke outcomes; report explicitly what is and is not verified."""
import hashlib,json,os,statistics,subprocess
from pathlib import Path
R=Path(__file__).resolve().parent; arms=('N','Z','C00','C10','C11','CS'); result={'status':'INCOMPLETE','arms':{},'limitations':['Cross-arm different training states are not same-state parity checks.','No full tensor per-step parity captured across separately trained arms.','No independent per-parameter feature gradient or optimizer delta capture.','No post-15000 runtime measured.','Old-token sample does not prove equivalent cache for every stage or image.','No map-on trainer test or final revised-config matrix audit in this diagnostic.']};series={}
for arm in arms:
 p=R/'runs'/arm/'events.jsonl'
 if not p.exists():result['arms'][arm]={'status':'NO_RECORD'};continue
 data=[json.loads(x) for x in p.read_text().splitlines()];steps=[x for x in data if x.get('event')=='STEP']; series[arm]=steps
 restore=next((x for x in data if x.get('event')=='RESTORED'),None);end=next((x for x in data if x.get('event')=='END'),None);fails=[x for x in data if x.get('event')=='FAIL']; cache=[x for x in data if x.get('event')=='MATCHED_GT_CACHE_COMPARISON'];timings=[x['elapsed_seconds'] for x in steps if 1010<=x['step']<=1100]
 r={'status':'COMPLETE_DIAGNOSTIC' if end and len(steps)==100 else 'FAILED_OR_INCOMPLETE','steps_recorded':len(steps),'restored':restore,'failure':fails,'cache_comparisons':cache,'end':end,'timing_1010_1100':{'count':len(timings),'mean_seconds':statistics.mean(timings) if timings else None,'median_seconds':statistics.median(timings) if timings else None,'min_seconds':min(timings) if timings else None,'max_seconds':max(timings) if timings else None}}
 if len(steps)==100:
  x=steps[-1];r['step_1100']={'before_callback':x['before_callback'],'after_callback':x['after_callback'],'population':x['population'],'candidate_refinement_reset_observed':x['before_callback']['count_sum']>0 and x['after_callback']['count_sum']==0}
 if arm=='CS' and steps:
  values=[x['route'] for x in steps if x.get('route')];r['cs_energy_checks']={'steps':len(values),'allclose':all(abs(v['selected_abs_norm']-v['combined_abs_norm']) <= 1e-7+1e-5*abs(v['combined_abs_norm']) for v in values)}
 result['arms'][arm]=r
if all(arm in series and series[arm] for arm in arms):
 result['first_step_parameter_hashes']={arm:series[arm][0].get('parameters_sha256') for arm in arms}
 result['camera_order']={arm:[x['stem'] for x in series[arm]] for arm in arms}
 result['camera_sequences_exact_equal']=all(result['camera_order'][arm]==result['camera_order']['N'] for arm in arms)
 result['first_step_hash_equalities']={a+' vs '+b:result['first_step_parameter_hashes'][a]==result['first_step_parameter_hashes'][b] for a,b in [('Z','C00'),('C10','C11'),('C10','CS')]}
result['status']='ALL_ARMS_EXECUTED_REVIEW_REQUIRED' if all(result['arms'][a]['status']=='COMPLETE_DIAGNOSTIC' for a in arms) else 'INFRASTRUCTURE_OR_DATA_GAP'
result['accounting']=subprocess.run(['sacct','-X','-j','22635049','--format=JobID,State,ExitCode,Elapsed,AllocTRES','--parsable2'],text=True,capture_output=True).stdout
result['slurm_collector']=os.environ.get('SLURM_JOB_ID')
result['source_sha256']={x.name:hashlib.sha256(x.read_bytes()).hexdigest() for x in (R/'smoke.py',R/'run.slurm',R/'collect.py')}
out=R/'RECEIPT.json'
with out.open('x') as f:json.dump(result,f,indent=2,sort_keys=True,allow_nan=False);f.write('\n');f.flush();os.fsync(f.fileno())
