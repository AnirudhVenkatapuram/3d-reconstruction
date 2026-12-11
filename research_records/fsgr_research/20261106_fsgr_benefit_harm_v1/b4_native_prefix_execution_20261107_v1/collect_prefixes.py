"""Aggregate authorized prefixes without selecting or retrying results."""
import hashlib,json,os,subprocess,traceback
from pathlib import Path
R=Path(__file__).resolve().parent
manifest=json.loads((R/'PREFIX_MATRIX.json').read_text());rows=[]
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(1048576),b''):h.update(b)
 return h.hexdigest()
for row in manifest['rows']:
 out=Path(row['output_dir']);result={'index':row['index'],'scene':row['scene'],'seed':row['seed'],'status':'FAIL_OR_MISSING'}
 try:
  p=json.loads((out/'paired_prefix.json').read_text());ck=Path(p['checkpoint']);side=out/'sidecar.pt'
  if p['step']!=1000 or p['next_step']!=1001 or p['scene']!=row['scene'] or p['seed']!=row['seed']:raise ValueError('identity or step')
  if p['step1000_adc_buffers']!={'grad2d_nonzero':0,'count_nonzero':0}:raise ValueError('nonzero ADC buffers')
  if sha(ck)!=p['checkpoint_sha256'] or sha(side)!=p['sidecar_sha256']:raise ValueError('file hash')
  if set(p['first_forward'])!={'rgb','camera','stem','losses'}:raise ValueError('first forward')
  result.update(status='PASS_PREFIX_OUTPUT_RESTORE_NOT_YET_TESTED',checkpoint=str(ck),checkpoint_sha256=p['checkpoint_sha256'],sidecar_sha256=p['sidecar_sha256'],adc=p['step1000_adc_buffers'])
 except BaseException as e:result.update(error=repr(e),traceback=traceback.format_exc())
 rows.append(result)
a=subprocess.run(['sacct','-X','-j','22651369','--format=JobID,State,ExitCode,Elapsed,AllocTRES','--parsable2'],check=True,capture_output=True,text=True).stdout
receipt={'status':'ALL_PREFIX_OUTPUTS_PRESENT_RESTORE_UNVERIFIED' if len(rows)==12 and all(r['status'].startswith('PASS_') for r in rows) else 'FAIL_OR_INCOMPLETE','rows':rows,'accounting':a,'limitations':['Actual independent prefix restore is not verified','B4 causal experiments remain gated','camera and points are target-assisted; resize origin remains uncertain'],'job_id':os.environ.get('SLURM_JOB_ID')}
with (R/'PREFIX_RECEIPT.json').open('x') as f:json.dump(receipt,f,indent=2,sort_keys=True);f.write('\n');f.flush();os.fsync(f.fileno())
print(receipt['status'])
