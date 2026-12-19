"""Fail-visible completion audit for the 44-row discovery array."""
import csv,hashlib,json,math,os,subprocess,traceback
from pathlib import Path
R=Path(__file__).resolve().parent;BASE=R.parent
D=BASE/'user_override_20261107_v1/discovery_core44_v1';MANIFEST=D/'CORE_MATRIX.json';RELEASE=D/'merged_candidate_v2/RELEASE.json'
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(1048576),b''):h.update(b)
 return h.hexdigest()
def close(a,b):return math.isclose(float(a),float(b),rel_tol=1e-6,abs_tol=1e-7)
def validate_summary(summary,expected,step=29999):
 if summary.get('status')!='SCORED' or summary.get('split')!='validation' or summary.get('step')!=step or summary.get('dreamsim_variant')!='open_clip_vitb32':raise ValueError('summary identity')
 rows=summary['per_view'];ids=[r['id'] for r in rows]
 if len(ids)!=len(expected) or len(ids)!=len(set(ids)) or set(ids)!=set(expected):raise ValueError('validation identity or completeness')
 vals={k:[] for k in ('dreamsim','psnr','ssim','lpips')}
 for row in rows:
  for k in vals:
   x=row['metrics'][k]
   if isinstance(x,bool) or not isinstance(x,(int,float)) or not math.isfinite(x):raise ValueError('nonfinite '+k)
   vals[k].append(x)
  for k in ('gt','pred'):
   if not Path(row[k]).is_file():raise ValueError('missing pair PNG '+row[k])
 for k in ('psnr','ssim','lpips'):
  if not close(summary[k],sum(vals[k])/len(ids)):raise ValueError('mean mismatch '+k)
 if not close(summary['dreamsim_mean'],sum(vals['dreamsim'])/len(ids)):raise ValueError('dreamsim mean mismatch')
 n=max(1,math.ceil(.2*len(ids)))
 if not close(summary['worst_20_percent_dreamsim'],sum(sorted(vals['dreamsim'],reverse=True)[:n])/n):raise ValueError('dreamsim tail mismatch')
 return True

def contrasts(rows):
 lookup={(r['capture'],r['seed'],r['repeat'],r['arm'],r['context']):r for r in rows if r['status']=='PASS_VALIDATED_OUTPUT'};out=[]
 for scene in ('t02','t04'):
  for seed in (42,43):
   def y(arm,context):
    item=lookup.get((scene,seed,0,arm,context));return None if item is None else item['metrics']['dreamsim_mean']
   def diff(a,b):return None if a is None or b is None else a-b
   eo=diff(y('C11','off'),y('C00','off'));en=diff(y('C11','aligned'),y('C00','aligned'))
   out.append({'capture':scene,'seed':seed,'E_off':eo,'E_on':en,'D':diff(en,eo),'R_off':diff(y('C11','off'),y('C10','off')),'R_on':diff(y('C11','aligned'),y('C10','aligned')),'K_off':diff(y('C11','off'),y('CS','off')),'K_on':diff(y('C11','aligned'),y('CS','aligned'))})
 return out

def run():
 manifest=json.loads(MANIFEST.read_text());release=json.loads(RELEASE.read_text())
 if release['core_manifest_sha256']!=sha(MANIFEST) or len(manifest['rows'])!=44:raise ValueError('manifest identity')
 proc=subprocess.run(['sacct','-X','-j','22644544','--format=JobID,State,ExitCode,ElapsedRaw,AllocTRES','--parsable2'],capture_output=True,text=True,check=True)
 accounting={r['JobID']:r for r in csv.DictReader(proc.stdout.splitlines(),delimiter='|')};rows=[]
 expected={}
 for capture in ('t02','t04'):
  p=Path('/scratch/qzf7nj/wriva/paper1_v2/splits')/capture/'heldout/100/transforms.json';expected[capture]={Path(x).stem for x in json.loads(p.read_text())['val_filenames']}
 for row in manifest['rows']:
  task='22644544_'+str(row['index']);account=accounting.get(task);out=Path(row['output_dir']);entry={k:row[k] for k in ('index','task_id','capture','seed','repeat','arm','context')};entry.update(status='FAIL_OR_MISSING',accounting=account,output_dir=str(out))
  try:
   if not account or account['State']!='COMPLETED' or account['ExitCode']!='0:0':raise ValueError('Slurm not COMPLETED 0:0')
   train=json.loads((out/'training_receipt.json').read_text());score=json.loads((out/'evaluation_summary.json').read_text())
   if train['status']!='TRAIN_COMPLETE' or train['step']!=29999 or train['row']!=row or train['saved_before_evaluation'] is not True:raise ValueError('training receipt identity')
   ck=Path(train['checkpoint']['path']);side=out/'sidecar.pt'
   if not ck.resolve().is_relative_to(out.resolve()) or sha(ck)!=train['checkpoint']['sha256'] or sha(side)!=train['sidecar_sha256']:raise ValueError('checkpoint/sidecar hash')
   validate_summary(score,expected[row['capture']]);
   if score['gaussian_count']!=train['gaussian_count']:raise ValueError('population mismatch')
   entry.update(status='PASS_VALIDATED_OUTPUT',metrics={k:score[k] for k in ('dreamsim_mean','worst_20_percent_dreamsim','psnr','ssim','lpips','gaussian_count')},per_view=score['per_view'],checkpoint_sha256=train['checkpoint']['sha256'],checkpoint_bytes=train['checkpoint']['bytes'],sidecar_sha256=train['sidecar_sha256'])
  except BaseException as e:entry.update(error=repr(e),traceback=traceback.format_exc(),checkpoint_present=(out/'training_receipt.json').exists())
  rows.append(entry)
 result={'status':'ALL_44_AUDITED' if all(x['status']=='PASS_VALIDATED_OUTPUT' for x in rows) else 'INCOMPLETE_OR_FAILED','source_lock_sha256':sha(R/'ANALYSIS_LOCK.md'),'manifest_sha256':sha(MANIFEST),'release_sha256':sha(RELEASE),'rows':rows,'prespecified_discovery_contrasts':contrasts(rows),'limitations':['two campus captures share one site','no scientific pass or confirmation release is implied','per-view validation quality cannot replace independent scenes','unverified hardware/calibration issues and metric conflicts remain'],'accounting':proc.stdout,'collector_job_id':os.environ.get('SLURM_JOB_ID')}
 with (R/'DISCOVERY_AUDIT.json').open('x') as f:json.dump(result,f,indent=2,sort_keys=True,allow_nan=False);f.write('\n');f.flush();os.fsync(f.fileno())
 print(result['status'],'valid',sum(r['status']=='PASS_VALIDATED_OUTPUT' for r in rows),'/',len(rows),flush=True)
if __name__=='__main__':run()
