"""Integrity and trajectory checks for the finite footprint pilot."""
from pathlib import Path
import datetime,json,subprocess,sys
run=Path(sys.argv[1]);spec=json.loads((run/'spec.json').read_text())
reference=json.loads((run/'resumed_8/training.json').read_text())
order=[row['stem'] for row in reference['log']]
report={'created_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'variants':{},'complete':True}
for name in ['footprint_2','footprint_4','footprint_8','native_restart_8']:
 path=run/name/'training.json'
 if not path.exists():
  report['variants'][name]={'complete':False};report['complete']=False;continue
 d=json.loads(path.read_text());checks={}
 checks['matched_camera_sequence']=order==[row['stem'] for row in d['log']]
 checks['both_splits_scored']=all((run/name/(split+'.json')).exists() and 'dreamsim' in json.loads((run/name/(split+'.json')).read_text())['aggregate'] for split in ['val','test'])
 if name.startswith('footprint_'):
  checks['expected_parameter_count']=d['trainable_parameters']==d['dimensions_per_gaussian']*d['total_gaussians']
  checks['frozen_base_unchanged']=d['frozen_model_hashes_before']==d['frozen_model_hashes_after']
  checks['adam_steps_correct']=all(value==spec['steps'] for value in d['optimizer_steps'].values())
  checks['export_reproduces_render']=d['export_render_error']<=1e-6
  checks['initial_render_matches_native']=d['initial_preflight']['maximum_rgb_error']<=5e-5
  checks['initial_loss_matches_native']=d['initial_preflight']['loss_error']<=1e-6
  checks['projected_gradients_match_native']=all(row['relative_gradient_error']<=1e-3 for row in d['initial_preflight']['gradient_parity'].values())
  checks['adapter_step_metadata_correct']=all(json.loads((run/name/(split+'.json')).read_text()).get('adapter_steps')==spec['steps'] for split in ['val','test'] if (run/name/(split+'.json')).exists())
 else:
  active=set(d['active_parameter_names']);frozen=set(d['initial_optimizers'])-active
  checks['explicit_active_restart']=d['restarted_active_adam'] is True
  checks['active_adam_reset_and_advanced']=all(d['initial_optimizers'][key]['step_range'] is None and d['final_optimizers'][key]['step_range']==[float(spec['steps'])]*2 for key in active)
  checks['frozen_adam_counters_unchanged']=all(d['initial_optimizers'][key]['step_range']==d['final_optimizers'][key]['step_range'] for key in frozen)
  checks['frozen_parameters_unchanged']=all(d['parameter_hashes_before'][key]==d['parameter_hashes_after'][key] for key in frozen)
 report['variants'][name]={'checks':checks,'complete':all(checks.values()),'cuda_device':d['cuda_device']}
 report['complete'] &=all(checks.values())
parity={}
for split in ['val','test']:
 a=run/'footprint_8'/(split+'.json');b=run/'native_restart_8'/(split+'.json')
 if a.exists() and b.exists():
  x={row['image_stem']:row for row in json.loads(a.read_text())['per_image']}
  y={row['image_stem']:row for row in json.loads(b.read_text())['per_image']}
  assert set(x)==set(y)
  parity[split]={'maximum_per_view_dreamsim_difference':max(abs(x[key]['dreamsim']-y[key]['dreamsim']) for key in x),
   'maximum_per_view_psnr_difference':max(abs(x[key]['psnr']-y[key]['psnr']) for key in x),
   'signed_mean_dreamsim_difference':sum(x[key]['dreamsim']-y[key]['dreamsim'] for key in x)/len(x)}
report['eight_variable_trajectory_comparison']=parity
# These are nonlinear600-step trajectories with different floating-point
# parameter origins. Exact equality is not expected; larger discrepancies
# require investigation before dimension comparisons are interpreted.
report['trajectory_agreement_for_interpretation']=len(parity)==2 and all(row['maximum_per_view_dreamsim_difference']<=.001 for row in parity.values())
report['complete'] &=report['trajectory_agreement_for_interpretation']
report['note']='Integrity audit, not a novelty or speedup claim. Final test scores never select an architecture. Large eight-variable trajectory discrepancies require investigation.'
(run/'completion_audit.json').write_text(json.dumps(report,indent=2)+'\n')
subprocess.run([sys.executable,str(Path(__file__).with_name('analyze_per_view.py')),str(run)],check=True)
(run/'STATUS.md').write_text(('All footprint controls and integrity checks completed successfully.' if report['complete'] else 'Footprint pilot has incomplete/failed integrity checks or a trajectory discrepancy; inspect completion_audit.json and Slurm logs.')+'\n\nRead RESULTS.md and VALIDATION_SENSITIVITY.md with completion_audit.json before interpreting the capacity comparison. No automatic replication or positive architecture claim.\n')
print(json.dumps(report,indent=2))
if not report['complete']:raise SystemExit(1)
