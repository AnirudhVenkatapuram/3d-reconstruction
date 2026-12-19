"""Prepare fixed CPU-only audit inputs from verified old metadata; never submit."""
import hashlib,json
from pathlib import Path
ROOT=Path(__file__).resolve().parent;BASE=ROOT.parent
OLD=BASE/'b1_b2_live_config_cpu_audit_20261107_v3';PURE=BASE/'b2_v7_pure_setup_identity_repair_20261107_v2'
OLD_SHA='b8c3746845fcf9ca97526ed8f18935962db01272db592cefd9647a4faa8f7ad0';ROWS_SHA='3a3ae4e41d0bf42849d14c1359bb209710d8fae32bfd85878217f1a53cadb330'
TASKS={f'{c}_s{s}_{a}' for c in ('t02','t04') for s in (42,43) for a in ('N','Z','C00','C10','C01','C11')}
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def save(path,obj):
 with path.open('x') as f:json.dump(obj,f,sort_keys=True,indent=2);f.write('\n')
def generate():
 if sha(OLD/'AUDIT_INPUTS.json')!=OLD_SHA or sha(PURE/'CONFIG_ROWS_DRAFT.json')!=ROWS_SHA:raise ValueError('upstream manifest')
 old=json.loads((OLD/'AUDIT_INPUTS.json').read_text());rows=json.loads((PURE/'CONFIG_ROWS_DRAFT.json').read_text())
 if set(old)!=TASKS or rows['status']!='DRAFT_NOT_RELEASED' or len(rows['rows'])!=48:raise ValueError('row family')
 for x in rows['rows'].values():
  if sha(x['contract_path'])!=x['contract_sha256']:raise ValueError('contract hash')
 authority={'status':'CONFIG_COMPARISON_AUTHORIZED','scope':'CPU_TEST_ONLY_NO_RELEASE','rows':rows['rows']};save(ROOT/'TEST_AUTHORITY_CPU_ONLY.json',authority)
 rowdir=ROOT/'row_specs';rowdir.mkdir(exist_ok=False);inputs={}
 for task,entry in sorted(old.items()):
  if sha(entry['path'])!=entry['sha256']:raise ValueError('old row hash')
  spec=json.loads(Path(entry['path']).read_text());pins=spec['source_and_input_sha256'];old_worker=str((OLD/'worker_guard.py').resolve());new_worker=str((ROOT/'worker_guard.py').resolve())
  if pins.pop(old_worker,None)!=sha(OLD/'worker_guard.py') or sha(ROOT/'worker_guard.py')!=sha(OLD/'worker_guard.py'):raise ValueError('worker source')
  pins[new_worker]=sha(ROOT/'worker_guard.py');run=ROOT/'RUN_INPUT'/task;spec.update(output_dir=str(run),legacy_constructor_output_dir=str(run/'legacy_worker'),audit_only=True,release='NONE')
  p=rowdir/(task+'.json');save(p,spec);inputs[task]={'path':str(p),'sha256':sha(p)}
 save(ROOT/'AUDIT_INPUTS.json',inputs)
 print(json.dumps({'rows':len(inputs),'manifest_sha256':sha(ROOT/'AUDIT_INPUTS.json'),'test_authority_sha256':sha(ROOT/'TEST_AUTHORITY_CPU_ONLY.json'),'status':'AUDIT_ONLY_NOT_RELEASE'}))
if __name__=='__main__':generate()
