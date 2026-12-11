"""User-authorized release after actual worker smoke and strict preflight."""
import hashlib,json,math,os,subprocess,sys,time,traceback
from pathlib import Path
R=Path(__file__).resolve().parent;D=R.parent;U=D.parent;C=D/'merged_candidate_v2';W=Path('/scratch/qzf7nj/wriva/fsgr_research/20261107_core44_worker_smoke_v2/t02_s42_r0_C10_aligned')
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(1048576),b''):h.update(b)
 return h.hexdigest()
def write(path,obj):
 with Path(path).open('x') as f:json.dump(obj,f,sort_keys=True,indent=2,allow_nan=False);f.write('\n');f.flush();os.fsync(f.fileno())
def job_ok(job):
 x=subprocess.run(['sacct','-X','-n','-P','-j',str(job),'--format=JobID,State,ExitCode'],check=True,capture_output=True,text=True).stdout.splitlines()
 if not any(line.split('|')[0]==str(job) and line.split('|')[1]=='COMPLETED' and line.split('|')[2]=='0:0' for line in x):raise RuntimeError('job not COMPLETED 0:0: '+str(job)+' '+str(x))
def main():
 job_ok(22644348);job_ok(22644419);job_ok(22644306);job_ok(22642531)
 for cmd,cwd in [(['sha256sum','-c','LOCK.sha256'],C),(['sha256sum','-c','SOURCE_LOCK.sha256'],D),(['sha256sum','-c','controls_v2_historical_map/SOURCE_SHA256.txt'],U),(['sha256sum','-c','LOCK.sha256'],U/'checkpoint_teacher_exclusion_v1')]:subprocess.run(cmd,cwd=cwd,check=True)
 if 'OK' not in (R/'teacher_22644419.out').read_text():raise RuntimeError('teacher hash check missing')
 parity=json.loads((U/'tensor_parity_v1/RECEIPT.json').read_text())
 if parity['status']!='PASS_ALL_REQUESTED_PAIRS':raise RuntimeError('parity not passed')
 manifest=json.loads((D/'CORE_MATRIX.json').read_text());rows=manifest['rows']
 if len(rows)!=44 or len({x['task_id'] for x in rows})!=44 or manifest['concurrency']!=16:raise RuntimeError('wrong matrix')
 expected_smoke=rows[7];train=json.loads((W/'training_receipt.json').read_text());summary=json.loads((W/'evaluation_summary.json').read_text())
 if expected_smoke['task_id']!='t02_s42_r0_C10_aligned' or train['row']!=expected_smoke or train['step']!=1001 or train['status']!='TRAIN_COMPLETE' or train['saved_before_evaluation'] is not True:raise RuntimeError('smoke training receipt')
 if sha(W/'step-000001001.ckpt')!=train['checkpoint']['sha256'] or train['checkpoint']['excluded_teacher_tensors']<1:raise RuntimeError('smoke checkpoint mismatch')
 if summary['status']!='VALIDATED_ONE_STEP_DIAGNOSTIC' or summary['step']!=1001 or summary['split']!='validation' or summary['dreamsim_variant']!='open_clip_vitb32':raise RuntimeError('smoke summary')
 t=json.loads(Path('/scratch/qzf7nj/wriva/paper1_v2/splits/t02/heldout/100/transforms.json').read_text());expect={Path(x).stem for x in t['val_filenames']};p=summary['per_view']
 if len(p)!=len(expect) or {x['id'] for x in p}!=expect:raise RuntimeError('incomplete validation')
 for x in p:
  if not all(math.isfinite(x['metrics'][k]) for k in ('psnr','ssim','lpips','dreamsim')):raise RuntimeError('invalid metric')
 for k in ('psnr','ssim','lpips','dreamsim_mean','worst_20_percent_dreamsim'):
  if not math.isfinite(summary[k]):raise RuntimeError('invalid summary')
 vals=[x['metrics']['dreamsim'] for x in p];n=max(1,math.ceil(len(vals)*.2))
 if abs(summary['dreamsim_mean']-sum(vals)/len(vals))>1e-9 or abs(summary['worst_20_percent_dreamsim']-sum(sorted(vals,reverse=True)[:n])/n)>1e-9:raise RuntimeError('summary aggregation mismatch')
 for row in rows:
  if Path(row['output_dir']).exists():raise RuntimeError('refuse existing scientific task output '+row['task_id'])
 q=subprocess.run(['squeue','-u','qzf7nj','-h','-o','%i|%j|%T|%b'],check=True,capture_output=True,text=True).stdout
 conflicts=[line for line in q.splitlines() if any(word in line for word in ('fsgr_','core44_worker','core44_discovery')) and 'core44_auto_release' not in line]
 if conflicts:raise RuntimeError('project jobs still present: '+repr(conflicts))
 # The locked trainer, smoke, manifest and input identities are bound before any scientific row.
 release={'status':'RELEASED_44','core_manifest_sha256':sha(D/'CORE_MATRIX.json'),'worker_sha256':sha(C/'worker.py'),'full_script_sha256':sha(C/'full.slurm'),'source_lock_sha256':sha(C/'LOCK.sha256'),'input_lock_sha256':sha(R/'INPUT_LOCK.json'),'parity_receipt_sha256':sha(U/'tensor_parity_v1/RECEIPT.json'),'smoke_summary_sha256':sha(W/'evaluation_summary.json'),'smoke_training_receipt_sha256':sha(W/'training_receipt.json'),'smoke_job':22644348,'teacher_hash_job':22644419,'gpu_limit':16,'scheduler_preflight':q,'authorization':'user-directed auto-launch after 1-step end-to-end test','limitations':['target-assisted WRIVA calibration','historical map includes threshold shift','step1001 tests do not guarantee final performance','two repeats for N and C00 only']}
 write(C/'RELEASE.json',release)
 logs=Path('/scratch/qzf7nj/wriva/fsgr_research/20261107_merged_discovery_core44_v1/slurm_logs');logs.mkdir(parents=True,exist_ok=True)
 command=['sbatch','--parsable','--output='+str(logs/'slurm_%A_%a.out'),str(C/'full.slurm')]
 proc=subprocess.run(command,check=True,capture_output=True,text=True);job=proc.stdout.strip().split(';')[0]
 if not job.isdigit():raise RuntimeError('unexpected sbatch response '+repr(proc.stdout))
 write(C/'SUBMITTED.json',{'array_job_id':job,'account':'ml_at_uva','array':'0-43%16','release_sha256':sha(C/'RELEASE.json'),'command':command,'submitted_utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())})
 print('CORE44_SUBMITTED '+job,flush=True)
try:main()
except BaseException as e:
 path=R/'AUTO_RELEASE_FAILURE.json'
 if not path.exists():write(path,{'status':'NOT_SUBMITTED_OR_SUBMISSION_UNCERTAIN','error':repr(e),'traceback':traceback.format_exc()})
 raise
