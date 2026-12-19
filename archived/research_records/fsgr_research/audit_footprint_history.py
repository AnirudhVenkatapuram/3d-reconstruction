"""Check Adam-history controls without changing the original quality gate."""
from pathlib import Path
import datetime,json,subprocess,sys
run=Path(sys.argv[1]);spec=json.loads((run/'spec.json').read_text());steps=spec['steps']
order=[row['stem'] for row in json.loads((run/'native_8_warm/training.json').read_text())['log']]
report={'created_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'variants':{},'complete':True}
for name in ['footprint_4_warm','native_4_warm','native_4_cold']:
 path=run/name/'training.json';checks={}
 if not path.exists():
  report['variants'][name]={'complete':False};report['complete']=False;continue
 d=json.loads(path.read_text())
 checks['camera_sequence_matches']=order==[row['stem'] for row in d['log']]
 checks['both_splits_scored']=all((run/name/(split+'.json')).exists() and 'dreamsim' in json.loads((run/name/(split+'.json')).read_text())['aggregate'] for split in ['val','test'])
 if name=='footprint_4_warm':
  checks['exactly_four_variables_per_gaussian']=d['trainable_parameters']==4*d['total_gaussians']
  checks['base_unchanged']=d['frozen_model_hashes_before']==d['frozen_model_hashes_after']
  checks['correct_loaded_groups']=set(d['loaded_optimizer_groups'])=={'scales','opacities'}
  checks['history_source_matches_base']=Path(d['optimizer_history_checkpoint']).resolve()==Path(spec['checkpoint']).resolve()
  checks['loaded_counters_correct']=all(value==30000 for value in d['initial_optimizer_steps'].values())
  checks['final_counters_correct']=all(value==30000+steps for value in d['optimizer_steps'].values())
  checks['export_render_parity']=d['export_render_error']<=1e-6
  p=d['initial_preflight']
  checks['initial_render_loss_parity']=p['maximum_rgb_error']<=5e-5 and p['loss_error']<=1e-6
  checks['jacobian_and_objective_gradient_parity']=all(max(row['relative_gradient_error'],row['relative_loss_gradient_error'])<=1e-3 for row in p['gradient_parity'].values())
 else:
  active=set(d['active_parameter_names']);frozen=set(d['initial_optimizers'])-active
  cold=name.endswith('cold')
  checks['correct_active_groups']=active=={'scales','opacities'}
  checks['requested_history_mode']=d['restarted_active_adam'] is cold
  checks['loaded_counters_correct']=all(d['initial_optimizers'][key]['step_range']==(None if cold else [30000.,30000.]) for key in active)
  checks['final_counters_correct']=all(d['final_optimizers'][key]['step_range']==([float(steps)]*2 if cold else [float(30000+steps)]*2) for key in active)
  checks['frozen_counters_unchanged']=all(d['initial_optimizers'][key]['step_range']==d['final_optimizers'][key]['step_range'] for key in frozen)
  checks['frozen_parameters_unchanged']=all(d['parameter_hashes_before'][key]==d['parameter_hashes_after'][key] for key in frozen)
 report['variants'][name]={'complete':all(checks.values()),'checks':checks,'cuda_device':d['cuda_device']}
 report['complete'] &=all(checks.values())
comparisons={}
for temperature in ['warm','cold']:
 pair={}
 for split in ['val','test']:
  paths=[run/f'{kind}_4_{temperature}'/(split+'.json') for kind in ['footprint','native']]
  if not all(path.exists() for path in paths):continue
  a,b=[{row['image_stem']:row for row in json.loads(path.read_text())['per_image']} for path in paths]
  assert set(a)==set(b)
  pair[split]={'maximum_per_view_dreamsim_difference':max(abs(a[key]['dreamsim']-b[key]['dreamsim']) for key in a),
               'signed_mean_dreamsim_difference':sum(a[key]['dreamsim']-b[key]['dreamsim'] for key in a)/len(a)}
 comparisons[temperature]=pair
report['native_adapter_comparisons']=comparisons
report['trajectory_agreement']=all(len(pair)==2 and all(row['maximum_per_view_dreamsim_difference']<=.001 for row in pair.values()) for pair in comparisons.values())
report['complete'] &=report['trajectory_agreement']
base=json.loads((run/'audit/val.json').read_text())
control_names=['full_native_reference','anchored_reference','native_8_warm','native_8_cold','native_4_warm','native_4_cold']
control_scores={name:json.loads((run/name/'val.json').read_text())['aggregate']['dreamsim'] for name in control_names if (run/name/'val.json').exists()}
candidate_path=run/'footprint_4_warm/val.json'
checks={}
if candidate_path.exists() and len(control_scores)==len(control_names):
 candidate=json.loads(candidate_path.read_text());score=candidate['aggregate']['dreamsim'];reference=min(control_scores.values())
 baseline={row['image_stem']:row['dreamsim'] for row in base['per_image']}
 values={row['image_stem']:row['dreamsim'] for row in candidate['per_image']}
 checks={'within_strongest_control_1pct':score<=1.01*reference,
 'retains_95pct_of_reference_improvement':base['aggregate']['dreamsim']-score>=.95*(base['aggregate']['dreamsim']-reference),
 'at_least_4_of_5_views_improve':sum(values[key]<baseline[key] for key in baseline)>=4,
 'no_large_per_view_regression':all(values[key]<=1.05*baseline[key]+.001 for key in baseline)}
report['validation_gate']={'checks':checks,'quality_references':control_scores,'qualified':report['complete'] and bool(checks) and all(checks.values())}
report['go_to_replication']=False
report['note']='Diagnostic optimizer-history study. Same original validation gate, no automatic replication. Native/adapter agreement must pass first. A successful four-variable control alone establishes neither architectural novelty, scene compression nor rendering speedup.'
(run/'completion_audit.json').write_text(json.dumps(report,indent=2)+'\n')
subprocess.run([sys.executable,str(Path(__file__).with_name('analyze_per_view.py')),str(run)],check=True)
(run/'STATUS.md').write_text(('All three optimizer-history controls and integrity checks completed.' if report['complete'] else 'Optimizer-history study has incomplete/failed controls or a trajectory discrepancy.')+'\n\nValidation gate: '+('passed' if report['validation_gate']['qualified'] else 'not passed')+'. Read completion_audit.json, RESULTS.md and VALIDATION_SENSITIVITY.md. No automatic replication or novelty claim.\n')
print(json.dumps(report,indent=2))
if not report['complete']:raise SystemExit(1)
