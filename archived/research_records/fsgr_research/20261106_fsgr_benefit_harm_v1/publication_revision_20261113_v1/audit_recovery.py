"""Validate all 16 full policy fits; report paired discovery contrasts."""
import csv,hashlib,json,math,os,subprocess,traceback
from pathlib import Path
R=Path('/sfs/gpfs/tardis/home/qzf7nj/nerf/local_artifacts/fsgr_research/20261106_fsgr_benefit_harm_v1/attention_full_20261110_v1');M=json.loads((R/'MATRIX.json').read_text());JOB=os.environ['ATTENTION_ARRAY_JOB']

def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for block in iter(lambda:f.read(1<<20),b''):h.update(block)
 return h.hexdigest()

def validate(row,account):
 out=Path(row['output_dir'])
 if not account or account['State']!='COMPLETED' or account['ExitCode']!='0:0':raise ValueError('Slurm state')
 train=json.loads((out/'training_receipt.json').read_text());score=json.loads((out/'evaluation_summary.json').read_text())
 if train['status']!='TRAIN_COMPLETE' or train['step']!=29999 or train['row']['task_id']!=row['task_id'] or train['row']['policy']!=row['policy'] or train['saved_before_evaluation'] is not True:raise ValueError('training receipt')
 ck=Path(train['checkpoint']['path']);side=out/'sidecar.pt'
 if not ck.resolve().is_relative_to(out.resolve()) or sha(ck)!=train['checkpoint']['sha256'] or sha(side)!=train['sidecar_sha256']:raise ValueError('checkpoint hashes')
 if score.get('status')!='SCORED' or score.get('step')!=29999 or score.get('split')!='validation' or score.get('dreamsim_variant')!='open_clip_vitb32':raise ValueError('evaluation identity')
 per=score['per_view'];ids=[v['id'] for v in per]
 expected={Path(x).stem for x in json.loads(Path('/scratch/qzf7nj/wriva/paper1_v2/splits/t04/heldout/100/transforms.json').read_text())['val_filenames']}
 if set(ids)!=expected or len(ids)!=len(expected):raise ValueError('view ids')
 values={k:[] for k in ('dreamsim','psnr','ssim','lpips')}
 for v in per:
  for k in values:
   z=v['metrics'][k]
   if not isinstance(z,(int,float)) or not math.isfinite(z):raise ValueError('nonfinite '+k)
   values[k].append(z)
  if not Path(v['gt']).is_file() or not Path(v['pred']).is_file():raise ValueError('render missing')
 checks={'dreamsim_mean':sum(values['dreamsim'])/len(per),'psnr':sum(values['psnr'])/len(per),'ssim':sum(values['ssim'])/len(per),'lpips':sum(values['lpips'])/len(per)}
 k=max(1,math.ceil(.2*len(per)));checks['worst_20_percent_dreamsim']=sum(sorted(values['dreamsim'],reverse=True)[:k])/k
 for key,value in checks.items():
  if not math.isclose(score[key],value,rel_tol=1e-6,abs_tol=1e-7):raise ValueError('summary mismatch '+key)
 if score['gaussian_count']!=train['gaussian_count']:raise ValueError('population mismatch')
 return {'status':'PASS_VALIDATED_OUTPUT','metrics':{k:score[k] for k in (*checks,'gaussian_count')},'per_view':per,'checkpoint_sha256':train['checkpoint']['sha256'],'sidecar_sha256':train['sidecar_sha256'],'elapsed_seconds':account['ElapsedRaw']}

def run():
 raw=subprocess.check_output(['sacct','-X','-j',JOB+',22956570','--format=JobID,State,ExitCode,ElapsedRaw,AllocTRES','-P'],text=True)
 ac={x['JobID']:x for x in csv.DictReader(raw.splitlines(),delimiter='|')};rows=[]
 for row in M['rows']:
  entry={k:row[k] for k in ('index','task_id','seed','arm','policy','output_dir')};entry['accounting']=ac.get(f"{JOB}_{row['index']}")
  if row['index']==4:
   row=dict(row);row['output_dir']='/scratch/qzf7nj/wriva/fsgr_research/20261113_attention_recovery_v1/attention_t04_s42_C11_aligned';entry['output_dir']=row['output_dir'];entry['original_accounting']=entry['accounting'];entry['accounting']=ac.get('22956570_4')
  try:entry.update(validate(row,entry['accounting']))
  except Exception as exc:entry.update(status='FAIL_OR_MISSING',error=repr(exc),traceback=traceback.format_exc())
  rows.append(entry)
 lookup={(x['seed'],x['arm'],x['policy']):x for x in rows if x['status']=='PASS_VALIDATED_OUTPUT'};effects=[]
 for seed in (42,43):
  aligned={arm:lookup.get((seed,arm,'aligned')) for arm in ('C00','C11')}
  for policy in M['policies']:
   c00=lookup.get((seed,'C00',policy));c11=lookup.get((seed,'C11',policy))
   if c00 and c11:
    effect=c11['metrics']['dreamsim_mean']-c00['metrics']['dreamsim_mean']
    base=None if not all(aligned.values()) else aligned['C11']['metrics']['dreamsim_mean']-aligned['C00']['metrics']['dreamsim_mean']
    effects.append({'seed':seed,'policy':policy,'C11_minus_C00':effect,'interaction_vs_aligned':None if base is None else effect-base,'C11_mean':c11['metrics']['dreamsim_mean'],'C00_mean':c00['metrics']['dreamsim_mean'],'C11_tail':c11['metrics']['worst_20_percent_dreamsim'],'C00_tail':c00['metrics']['worst_20_percent_dreamsim']})
 result={'supersedes_failed_submission':'22788243 (all tasks failed before worker startup)', 'job_id_array':JOB,'status':'ALL_16_VALIDATED' if all(x['status']=='PASS_VALIDATED_OUTPUT' for x in rows) else 'INCOMPLETE_OR_FAILED','rows':rows,'contrasts':effects,'limitations':['t04 is one campus capture','two seeds are descriptive only','per-view scores are correlated','parity gate failure for sparse near-zero-gradient scales is disclosed','threshold controls preserve mean effective threshold; permuted also preserves its histogram','no claim about VGGT internal attention architecture'],'job_id':os.environ.get('SLURM_JOB_ID'),'source_matrix_sha256':sha(R/'MATRIX.json')}
 with (Path('/sfs/gpfs/tardis/home/qzf7nj/nerf/local_artifacts/fsgr_research/20261106_fsgr_benefit_harm_v1/publication_revision_20261113_v1')/'RECOVERED_ATTENTION_AUDIT.json').open('x') as f:json.dump(result,f,indent=2,sort_keys=True,allow_nan=False)
 print(result['status'],sum(x['status']=='PASS_VALIDATED_OUTPUT' for x in rows),'/',len(rows))
 print(json.dumps(effects,indent=2))
if __name__=='__main__':run()
