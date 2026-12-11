#!/usr/bin/env python3
"""Collect F/R/S/FA correctness from real sacct and pinned probe receipts.

Produces an evidence check only; never releases a phase. Contract/job inventory
must be prepared by master from the complete correctness and shared GPU work.
"""
import argparse,hashlib,json,os,re,subprocess
from pathlib import Path
from phase_contract import parse_sacct

HEX=re.compile(r'^[0-9a-f]{64}$');JOB=re.compile(r'^\d+(?:_\d+)?$');TASK=re.compile(r'^U2-(t0[24])-(42|43)-([01])-(F|R|S|FA)$')
COMPONENTS=('pipeline','optimizers','schedulers','scaler','camera_queue','camera_sampler','train_cameras','rng')
class Refused(RuntimeError):pass

def read(path,expected):
 if not isinstance(expected,str) or not HEX.fullmatch(expected):raise Refused('invalid expected hash')
 fd=os.open(path,os.O_RDONLY|getattr(os,'O_NOFOLLOW',0))
 with os.fdopen(fd,'rb') as f:raw=f.read()
 if hashlib.sha256(raw).hexdigest()!=expected:raise Refused('receipt hash mismatch')
 return raw

def read_obj(path,expected):
 try:x=json.loads(read(path,expected))
 except (ValueError,UnicodeError) as exc:raise Refused('invalid JSON') from exc
 if not isinstance(x,dict):raise Refused('expected JSON object')
 return x

def check_sha(x):
 if not isinstance(x,str) or not HEX.fullmatch(x):raise Refused('missing digest')
 return x

def verify_snapshot(root,expected):
 root=Path(root).resolve();pins=read_obj(root/'SOURCE_PIN.json',expected)
 expected_files={p.name for pattern in ('*.py','*.slurm') for p in root.glob(pattern)}
 if set(pins)!=expected_files:raise Refused('source inventory changed')
 for name,value in pins.items():
  if Path(name).name!=name:raise Refused('invalid source path')
  read(root/name,value)

def validate_evidence(runs):
 if set(runs)!={'F','R','S','FA'}:raise Refused('four feature routes required')
 matches={};diag={}
 for arm,run in runs.items():
  m=TASK.fullmatch(str(run.get('task_id','')))
  if not m or m.group(4)!=arm:raise Refused('wrong route/task')
  matches[arm]=m.groups()[:3];d=run.get('first_step_diagnostic')
  if not isinstance(d,dict):raise Refused('first-step evidence missing')
  for boundary in ('before','after_iteration'):
   if not isinstance(d.get(boundary),dict):raise Refused('missing boundary')
  b=d['before'].get('components');a=d['after_iteration'];feat=d.get('feature')
  if not isinstance(b,dict) or any(k not in b for k in COMPONENTS):raise Refused('missing pre-state')
  for k in COMPONENTS:check_sha(b[k])
  if not isinstance(a.get('parameter_gradients'),dict) or not a['parameter_gradients']:raise Refused('missing parameter gradients')
  for v in a['parameter_gradients'].values():check_sha(v)
  for k in ('loss','loss_dict','means2d_absgrad'):check_sha(a.get(k))
  check_sha(d.get('adc_absgrad_sha256'));check_sha(d.get('photo_adc_sha256'))
  if not isinstance(feat,dict) or feat.get('route')!=('S' if arm=='S' else 'F'):raise Refused('feature route evidence missing')
  for k in ('raw_sha256','applied_sha256'):check_sha(feat.get(k))
  if feat.get('raw_nonzero') is not True or feat.get('applied_nonzero') is not (arm!='S'):raise Refused('feature gradient control failed')
  diag[arm]=d
 if len(set(matches.values()))!=1:raise Refused('routes are not the same capture/seed/repeat')
 f=diag['F'];r=diag['R'];s=diag['S'];fa=diag['FA']
 for arm in ('R','S','FA'):
  if any(diag[arm]['before']['components'][k]!=f['before']['components'][k] for k in COMPONENTS):raise Refused('pre-state mismatch '+arm)
 for arm in ('R','FA'):
  a=diag[arm]['after_iteration'];base=f['after_iteration']
  if any(a[k]!=base[k] for k in ('loss','loss_dict','parameter_gradients','means2d_absgrad')):raise Refused('feature gradient/loss parity failed '+arm)
  if diag[arm]['feature']['raw_sha256']!=f['feature']['raw_sha256'] or diag[arm]['feature']['applied_sha256']!=f['feature']['applied_sha256']:raise Refused('feature path parity failed '+arm)
 if s['feature']['raw_sha256']!=f['feature']['raw_sha256']:raise Refused('sham raw feature mismatch')
 for arm in ('R','S','FA'):
  if f['photo_adc_sha256']!=diag[arm]['photo_adc_sha256']:raise Refused('photo ADC capture differs '+arm)
 if s['after_iteration']['means2d_absgrad']!=s['photo_adc_sha256']:raise Refused('sham ADC differs from photo capture')
 for arm in ('F','S','FA'):
  d=diag[arm]
  if d['adc_absgrad_sha256']!=d['after_iteration']['means2d_absgrad']:raise Refused('combined ADC not consumed '+arm)
 if r['adc_absgrad_sha256']!=r['photo_adc_sha256']:raise Refused('R photo ADC not consumed')
 if r['adc_absgrad_sha256']==r['after_iteration']['means2d_absgrad']:raise Refused('ADC manipulation ineffective')
 return {'status':'CONDITIONAL_ROUTE_CHECK_PASS','same_case':list(matches['F']),'quality_result':False,'launch_allowed':False}

def main(contract_path,contract_sha,output_path,runner=subprocess.run):
 c=read_obj(contract_path,contract_sha)
 required={'version','phase','mode','spec_sha256','manifest_sha256','source_sha256','input_sha256','jobs','runs'}
 if set(c)!=required or c['version']!=1 or c['phase']!='U2' or c['mode']!='correctness':raise Refused('bad contract')
 for k in ('spec_sha256','manifest_sha256','source_sha256','input_sha256'):check_sha(c[k])
 jobs=c['jobs']
 if not isinstance(jobs,list) or not 4<=len(jobs)<=32 or len(set(jobs))!=len(jobs) or any(not isinstance(j,str) or not JOB.fullmatch(j) for j in jobs):raise Refused('invalid complete job inventory')
 root=Path(__file__).resolve().parent;verify_snapshot(root,c['source_sha256'])
 if not isinstance(c['runs'],dict) or set(c['runs'])!={'F','R','S','FA'}:raise Refused('missing route receipts')
 runs={};seen=set()
 for arm,e in c['runs'].items():
  if not isinstance(e,dict) or set(e)!={'result_path','result_sha256','device_path','device_sha256'}:raise Refused('bad receipt binding')
  result=read_obj(e['result_path'],e['result_sha256']);device=read_obj(e['device_path'],e['device_sha256']);job=result.get('slurm_id')
  if job not in jobs or job in seen:raise Refused('wrong or duplicate route job')
  seen.add(job)
  if result.get('phase')!='U2' or result.get('mode')!='correctness' or result.get('status')!='PROBE_OUTPUT_NOT_YET_AUDITED' or result.get('first_step')!=1001 or result.get('last_step')!=1100 or result.get('growth_callback_observed') is not True:raise Refused('invalid or incomplete bounded probe result')
  for k in ('spec_sha256','manifest_sha256','source_manifest_sha256','input_lock_sha256'):
   expected=c[{'source_manifest_sha256':'source_sha256','input_lock_sha256':'input_sha256'}.get(k,k)]
   if result.get(k)!=expected:raise Refused('result pin mismatch '+k)
  if device.get('phase')!='U2' or device.get('mode')!='correctness' or device.get('task_id')!=result.get('task_id') or device.get('probe_id')!=result.get('probe_id') or device.get('slurm_id')!=job or device.get('gpu_type')!='NVIDIA RTX A6000' or device.get('account')!='ml_at_uva' or device.get('source_manifest_sha256')!=c['source_sha256'] or device.get('input_lock_sha256')!=c['input_sha256']:raise Refused('device receipt mismatch')
  runs[arm]=result
 cmd=['sacct','-X','-P','-n','-j',','.join(jobs),'--format=JobID,State,ElapsedRaw,AllocTRES,ExitCode,Account,Partition']
 p=runner(cmd,check=False,capture_output=True,text=True,timeout=30)
 if p.returncode!=0:raise Refused('sacct failed')
 rows=[]
 for line in p.stdout.splitlines():
  if not line.strip():continue
  f=line.rstrip('|').split('|')
  if len(f)!=7 or f[5]!='ml_at_uva' or not (f[6]=='gpu' or f[6].startswith('gpu-')):raise Refused('account/partition mismatch')
  rows.append('|'.join(f[:5]))
 try:a=parse_sacct('\n'.join(rows))
 except (TypeError,ValueError) as exc:raise Refused('bad accounting') from exc
 if set(a)!=set(jobs):raise Refused('missing or extra accounting rows')
 if any(v['state']!='COMPLETED' or v['exit_code']!='0:0' or v['gpu_count']!=1 or v['elapsed_seconds']<=0 for v in a.values()):raise Refused('non-complete or invalid GPU accounting')
 seconds=sum(v['elapsed_seconds'] for v in a.values())
 if seconds>14400:raise Refused('correctness cap exceeded')
 result=validate_evidence(runs)
 result.update(contract_sha256=contract_sha,allocated_gpu_seconds=seconds,accounting_command=cmd,accounting_rows=rows,limitations=['Exact-hash parity can be inconclusive for nondeterministic execution.','Complete job inventory and same-user receipt authorship are not independently proven.','Raw input and real-device correctness require separate phase review.'])
 fd=os.open(output_path,os.O_WRONLY|os.O_CREAT|os.O_EXCL|getattr(os,'O_NOFOLLOW',0),0o600)
 with os.fdopen(fd,'w') as f:json.dump(result,f,indent=2,sort_keys=True);f.write('\n');f.flush();os.fsync(f.fileno())
 return result
if __name__=='__main__':
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--contract',required=True);p.add_argument('--contract-sha256',required=True);p.add_argument('--output',required=True);a=p.parse_args()
 try:main(a.contract,a.contract_sha256,a.output)
 except Exception as e:print(f'COLLECTION_REFUSED: {type(e).__name__}: {e}',file=__import__('sys').stderr);raise SystemExit(1)
