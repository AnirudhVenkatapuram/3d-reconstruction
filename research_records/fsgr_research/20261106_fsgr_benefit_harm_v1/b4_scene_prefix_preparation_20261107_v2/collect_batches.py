import json,os,subprocess
from pathlib import Path
R=Path(__file__).resolve().parent
names=('deep_blending_playroom','mip360_bicycle','mip360_garden','mip360_room','tanks_temples_train','tanks_temples_truck');rows={}
for name in names:
 p=R/'BATCH_RESULTS_v2'/f'{name}.json';rows[name]=json.loads(p.read_text()) if p.exists() else {'status':'MISSING'}
accounting=subprocess.run(['sacct','-X','-j','22650955','--format=JobID,State,ExitCode,Elapsed','--parsable2'],capture_output=True,text=True,check=True).stdout
obj={'status':'PASS_ALL_SIX_ACTUAL_CPU_BATCH_ONLY' if all(x['status']=='PASS_ACTUAL_CPU_BATCH_ONLY' for x in rows.values()) else 'FAIL_OR_INCOMPLETE','scenes':rows,'accounting':accounting,'job_id':os.environ.get('SLURM_JOB_ID'),'limitations':['CPU-only pin-memory operation was replaced by identity','GPU training, real prefix restore and train-only teacher context remain unverified','no statistical or scientific B4 release']}
with (R/'BATCH_RECEIPT.json').open('x') as f:json.dump(obj,f,indent=2,sort_keys=True);f.write('\n');f.flush();os.fsync(f.fileno())
print(obj['status'])
