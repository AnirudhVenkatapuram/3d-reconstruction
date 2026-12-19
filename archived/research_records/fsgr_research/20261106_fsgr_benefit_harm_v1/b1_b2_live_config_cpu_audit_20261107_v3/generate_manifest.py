"""Freeze 24 CPU audit row specs from existing source/paused receipts; no execution."""
import hashlib,json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parent;BASE=ROOT.parent
RECEIPT=BASE/'b1_master_20261107_v2/FULL_CONFIG_RECEIPT_22617004.json';RECEIPT_SHA='2779a2dda687a5a57cbb3e5c5424f27651e4a9381a298b432875d8f896acbb8c'
JOURNALS=BASE/'b1_b2_full_config_audit_20261107_v1/AUDIT_22617004'
LEGACY=BASE.parent/'20261106_understanding_allocation_v1/u1/source_worker/u2_integrated_guard_v18'
PYTHON=Path('/home/qzf7nj/.conda/envs/ns2/bin/python').resolve()
SOURCE_SPEC=BASE/'b2_pure_config_factory_20261107_v2/SOURCE_SPEC.json'
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def save(path,value):
 with path.open('x') as f:json.dump(value,f,indent=2,sort_keys=True);f.write('\n')
def generate():
 if sha(RECEIPT)!=RECEIPT_SHA:raise ValueError('paused master receipt')
 r=json.loads(RECEIPT.read_text());expected={f'{c}_s{s}_{a}' for c in ('t02','t04') for s in (42,43) for a in ('N','Z','C00','C10','C01','C11')}
 if r['status']!='PASS' or len(r['rows'])!=24 or {x['task_id'] for x in r['rows']}!=expected:raise ValueError('receipt rows')
 inputs={};paths=ROOT/'row_specs';paths.mkdir(exist_ok=False)
 for entry in r['rows']:
  task=entry['task_id'];capture,stag,arm=task.split('_');seed=int(stag[1:]);journal=JOURNALS/(task+'.jsonl')
  if entry['status']!='PASS' or entry['returncode']!=0 or sha(journal)!=entry['journal_sha256']:raise ValueError('row journal')
  found=[x for x in map(json.loads,journal.read_bytes().splitlines()) if x.get('event')=='CONSTRUCTED'];
  if len(found)!=1:raise ValueError('source receipt')
  receipt=found[0]['source_receipt']
  if (receipt['capture'],receipt['seed'],receipt['arm'])!=(capture,seed,arm) or receipt['trainer_setup'] is not False or receipt['scientific_fit'] is not False:raise ValueError('source receipt identity')
  plan=(Path('/scratch/qzf7nj/wriva/fsgr_research')/f'20261101_{capture}_paired_growth_attribution_v1/PLAN.json').resolve(strict=True)
  if sha(plan)!=receipt['legacy_source_plan_sha256']:raise ValueError('historical plan hash')
  source=(plan.parent/'source').resolve(strict=True);data=json.loads(plan.read_text());pins={str(plan):sha(plan),str((LEGACY/'SOURCE_PIN.json').resolve()):sha(LEGACY/'SOURCE_PIN.json'),str((ROOT/'worker_guard.py').resolve()):sha(ROOT/'worker_guard.py')}
  if pins[str((LEGACY/'SOURCE_PIN.json').resolve())]!=receipt['legacy_manifest_sha256']:raise ValueError('legacy manifest hash')
  for name,digest in data['source_sha256'].items():
   p=(source/name).resolve(strict=True)
   if not p.is_relative_to(source) or sha(p)!=digest:raise ValueError('historical source mismatch '+str(p))
   pins[str(p)]=digest
  run_dir=ROOT/'RUN_INPUT'/task
  spec={'capture':capture,'seed':seed,'arm':arm,'python_executable':str(PYTHON),'python_executable_sha256':sha(PYTHON),'legacy_constructor_timeout_seconds':600,'output_dir':str(run_dir),'legacy_constructor_output_dir':str(run_dir/'legacy_worker'),'historical_source_root':str(source),'source_and_input_sha256':pins,'audit_source_spec_sha256':sha(SOURCE_SPEC),'audit_only':True,'release':'NONE'}
  path=paths/(task+'.json');save(path,spec);inputs[task]={'path':str(path),'sha256':sha(path)}
 if set(inputs)!=expected:raise ValueError('task family')
 save(ROOT/'AUDIT_INPUTS.json',inputs)
 print(json.dumps({'status':'MANIFEST_PREPARED_NOT_RELEASE','rows':len(inputs),'manifest_sha256':sha(ROOT/'AUDIT_INPUTS.json')}))
if __name__=='__main__':generate()
