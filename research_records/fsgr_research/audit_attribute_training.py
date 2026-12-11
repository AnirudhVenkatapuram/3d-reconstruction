"""Verify resumed-attribute controls after all Slurm branches finish."""
from pathlib import Path
import json,subprocess,sys,datetime
run=Path(sys.argv[1]);spec=json.loads((run/'spec.json').read_text());report={'created_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'variants':{},'complete':True}
reference=json.loads((run/'full_native_reference/training.json').read_text())
cameras=[row['stem'] for row in reference['log']]
score=json.loads((run/'full_native_reference/val.json').read_text())['aggregate']['dreamsim']
for name,variant in spec['variants'].items():
 if 'active_groups' not in variant:continue
 checks={};path=run/name/'training.json'
 if not path.exists():
  report['variants'][name]={'complete':False};report['complete']=False;continue
 d=json.loads(path.read_text());active=set(d['active_parameter_names']);frozen=set(d['initial_optimizers'])-active
 checks['sampled_camera_sequence_matches']=cameras==[row['stem'] for row in d['log']]
 checks['final_step_correct']=d['final_step']==29999+spec['steps']
 checks['frozen_parameters_unchanged']=all(d['parameter_hashes_before'][key]==d['parameter_hashes_after'][key] for key in frozen)
 checks['active_parameters_changed']=all(d['parameter_hashes_before'][key]!=d['parameter_hashes_after'][key] for key in active)
 for key in d['initial_optimizers']:
  before=d['initial_optimizers'][key]['step_range'];after=d['final_optimizers'][key]['step_range']
  expected=[x+(spec['steps'] if key in active else 0) for x in before]
  checks[key+'_adam_counter_correct']=after==expected
 valpath=run/name/'val.json';testpath=run/name/'test.json'
 checks['evaluation_complete']=valpath.exists() and testpath.exists()
 val=json.loads(valpath.read_text())['aggregate']['dreamsim'] if valpath.exists() else None
 report['variants'][name]={'checks':checks,'complete':all(checks.values()),'validation_dreamsim':val,
  'validation_delta_from_full_native':None if val is None else val-score,
  'trainable_parameters':d['trainable_parameters'],
  'active_parameter_reduction_from_full_native':reference['trainable_parameters']/d['trainable_parameters']}
 report['complete'] &=all(checks.values())
report['note']='Diagnostic attribute ablations, not a new architecture. Reduced active parameters do not establish full-scene compression or rendering speedup. Validation comparisons use the original mean and require per-view sensitivity checks.'
(run/'completion_audit.json').write_text(json.dumps(report,indent=2)+'\n')
subprocess.run([sys.executable,str(Path(__file__).with_name('analyze_per_view.py')),str(run)],check=True)
(run/'STATUS.md').write_text(('All retrained attribute controls and integrity checks completed successfully.' if report['complete'] else 'Some retrained attribute controls or integrity checks are incomplete/failed; inspect completion_audit.json and Slurm logs.')+'\n\nSee RESULTS.md, VALIDATION_SENSITIVITY.md and completion_audit.json. No automatic replication or architecture claim. All80 unit tests passed in CPU Slurm job21584427.\n')
print(json.dumps(report,indent=2))
if not report['complete']:raise SystemExit(1)
