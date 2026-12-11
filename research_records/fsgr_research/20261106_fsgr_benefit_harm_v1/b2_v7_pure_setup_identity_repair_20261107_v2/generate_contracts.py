"""Produce non-release B2 row config contracts from verified CPU baselines."""
import copy,hashlib,json
from pathlib import Path
HERE=Path(__file__).resolve().parent;BASE=HERE.parent
PLAN=BASE/'PLANNED_TASKS_v1.json';JOIN=BASE/'b1_master_20261107_v2/LIVE_CONFIG_JOIN_22621258_22623410.json';BASE_RECEIPT=BASE/'b1_master_20261107_v2/FULL_CONFIG_RECEIPT_22617004.json';JOIN_AUDIT=BASE/'b1_live_config_join_audit_20261107_v1/RECEIPT.json'
WORKSPACE=BASE.parents[2];OUTPUT_ROOT=Path('/sfs/weka/scratch/qzf7nj/wriva/fsgr_research/20261106_fsgr_benefit_harm_v1/b2_reconciled_candidate_outputs')
def sha(b):return hashlib.sha256(b).hexdigest()
def read(path):return Path(path).read_bytes()
def canonical(obj):return json.dumps(obj,ensure_ascii=True,sort_keys=True,separators=(',',':'),allow_nan=False).encode('ascii')
def save(p,obj):
 with p.open('x') as f:json.dump(obj,f,sort_keys=True,indent=2);f.write('\n')
def generate():
 rows=[x for x in json.loads(read(PLAN))['rows'] if x['phase']=='B2'];join=json.loads(read(JOIN));verified=json.loads(read(JOIN_AUDIT));baseline=json.loads(read(BASE_RECEIPT));base={x['task_id']:x for x in baseline['rows']};source=json.loads(read(HERE/'SOURCE_SPEC.json'))
 if verified['status']!='VERIFIED_CPU_V5_DERIVED_ONLY_NOT_RELEASE' or verified['join_sha256']!=sha(read(JOIN)) or verified['baseline_receipt_sha256']!=sha(read(BASE_RECEIPT)) or len(rows)!=48 or len({x['task_id'] for x in rows})!=48:raise ValueError('invalid prior evidence or plan')
 if any(p.is_symlink() for p in (OUTPUT_ROOT,*OUTPUT_ROOT.parents)):raise ValueError('output path symlink')
 for kind,name in [('C','provider_c.py'),('NZ','provider_nz.py')]:
  if source['providers'][kind]!={'path':str(HERE/name),'sha256':sha(read(HERE/name))}:raise ValueError('provider spec differs')
 contracts=HERE/'contracts';contracts.mkdir(exist_ok=False);mapping={};used=set()
 for row in rows:
  if row['status']!='NOT_RELEASED' or row['context']!='off' or row['engine']!='splatfacto' or row['objective']!='vggt':raise ValueError('unexpected row')
  name=row['task_id'];task=f"{row['scene']}_s{row['seed']}_{row['arm']}";entry=join['tasks'][task];raw=read(WORKSPACE/entry['journal'])
  if sha(raw)!=entry['sha256']:raise ValueError('join journal')
  comps=[x for x in map(json.loads,raw.splitlines()) if x.get('event')=='COMPARISON']
  if len(comps)!=1:raise ValueError('comparison count')
  basefile=BASE/'b1_b2_full_config_audit_20261107_v1/AUDIT_22617004'/(task+'.jsonl');rawbase=read(basefile)
  if sha(rawbase)!=base[task]['journal_sha256']:raise ValueError('baseline journal')
  full=[x for x in map(json.loads,rawbase.splitlines()) if x.get('event')=='FULL_CONFIG' and x.get('status')=='PASS']
  if len(full)!=1 or sha(canonical(full[0]['canonical']))!=base[task]['config_sha256']:raise ValueError('baseline config')
  paused=full[0]['canonical'];active=copy.deepcopy(paused);before=dict(paused['fields']);target=copy.deepcopy(comps[0]['replacements']['_target']['after']);kind='NZ' if row['arm'] in ('N','Z') else 'C'
  if target['factory_source_sha256']!=source['providers'][kind]['sha256']:raise ValueError('audited provider byte mismatch')
  target['factory_source_path']=source['providers'][kind]['path'];setup=OUTPUT_ROOT/name/'trainer'
  if setup in used:raise ValueError('duplicate output')
  used.add(setup);after={'_target':target,'output_dir':{'kind':'path','value':str(setup)}}
  for field in active['fields']:
   if field[0] in after:field[1]=after[field[0]]
  changes={k:{'before':before[k],'after':after[k]} for k in ('_target','output_dir')}
  contract={'task_id':task,'scientific_task_id':name,'receipt_path':str(BASE_RECEIPT),'receipt_sha256':sha(read(BASE_RECEIPT)),'journal_path':str(basefile),'replacements':changes,'setup_output_dir':str(setup),'status':'PROSPECTIVE_CONFIG_CONTRACT_NOT_RELEASE'}
  path=contracts/(name+'.json');save(path,contract);mapping[name]={'contract_path':str(path),'contract_sha256':sha(read(path)),'active_config_sha256':sha(canonical(active)),'setup_output_dir':str(setup)}
 save(HERE/'CONFIG_ROWS_DRAFT.json',{'status':'DRAFT_NOT_RELEASED','source_plan_sha256':sha(read(PLAN)),'verified_join_sha256':sha(read(JOIN_AUDIT)),'source_spec_sha256':sha(read(HERE/'SOURCE_SPEC.json')),'rows':mapping})
 print(json.dumps({'status':'DRAFT_NOT_RELEASED','rows':len(mapping),'manifest_sha256':sha(read(HERE/'CONFIG_ROWS_DRAFT.json'))}))
if __name__=='__main__':generate()
