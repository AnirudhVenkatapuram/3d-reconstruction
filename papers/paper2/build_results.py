"""Render descriptive validation tables from saved artifacts; never score tests."""
from pathlib import Path
import hashlib,json

here=Path(__file__).resolve().parent
root=here.parents[3]/'local_artifacts/fsgr_research'
inputs={}
def read(name):
 path=root/name
 if not path.exists():return None
 inputs[name]=hashlib.sha256(path.read_bytes()).hexdigest()
 return json.loads(path.read_text())

def metrics(row):
 return ' | '.join(f"{row[key]:.6f}" for key in ['dreamsim','psnr','ssim','lpips'])

lines=['# Recorded validation results','',
'Draft supplement. Lower DreamSim/LPIPS and higher PSNR/SSIM are better. Reporting tests have not selected these settings. Dense evaluation overlaps training by design; held-out evaluation is excluded from student and teacher. Tables retain failed gates and pending cases.','',
'## Locked magnitude-rank replication','',
'| Capture and initial seed | Protocol | Native DreamSim | Rank DreamSim | Change | Gate |','|---|---|---:|---:|---:|---|']
rank=read('WRIVA_RANK_CONFIRMATION.json')
if rank:
 for row in rank['cases']:
  if row['status']!='complete':continue
  a=row['metrics'];lines.append(f"| {row['case']} | {row['protocol']} | {a['stock']['dreamsim']:.8f} | {a['saliency_rank']['dreamsim']:.8f} | {row['relative_dreamsim_change_percent']:+.3f}% | {'pass' if row['qualified'] else 'fail'} |")
lines+=['','## Geometric-prior discovery: all weights and masks','',
'| Protocol | Mask | Arm | DreamSim | PSNR | SSIM | LPIPS | Gaussians | All-reference gate |','|---|---|---|---:|---:|---:|---:|---:|---|']
discovery=read('WRIVA_DEPTH_DISCOVERY.json')
if discovery:
 for key,item in discovery['studies'].items():
  protocol=item['spec']['protocol'];result=item['result']
  for arm,row in result['arms'].items():
   if row['status']!='complete':continue
   gate=result['comparisons'].get(arm,{}).get('qualified_for_confirmation')
   lines.append(f"| {protocol} | {result['confidence_policy']} | {arm} | {metrics(row['aggregate'])} | {row['audit']['final_count']} | {'reference' if gate is None else 'pass' if gate else 'fail'} |")
lines+=['','## Frozen geometric-prior diagnostic replication','',
'Weight0.001, quantile mask, same schedule in all cases. Per-view failure in discovery was preserved; these replications are diagnostic.','',
'| Capture | Initial seed | Protocol | Original native30k | Stronger native33k | Native depth-output control | Geometric prior | All-reference per-view gates |','|---|---:|---|---:|---:|---:|---:|---|']
confirmation=read('WRIVA_DEPTH_CONFIRMATION.json')
if confirmation:
 for row in confirmation['cases']:
  prefix=f"| {row['capture']} | {row['training_seed']} | {row['protocol']} | "
  if row['status']!='complete':lines.append(prefix+'pending | pending | pending | pending | pending |');continue
  a=row['metrics'];values=' | '.join(f"{a[k]['dreamsim']:.8f}" for k in ['original_native','stronger_native','native_depth_output','candidate'])
  lines.append(prefix+values+f" | {'pass' if row['all_per_view_gates_passed'] else 'fail'} |")
lines+=['','## Gradient-routing screen','',
'Quantile targets and weight0.001 fixed. Separate-all controls branch/density-statistic effects; shape-frozen versus separate-all isolates shape gradients.','',
'| Protocol | Arm | DreamSim | PSNR | SSIM | LPIPS | Gaussians | Gate against native and routing controls |','|---|---|---:|---:|---:|---:|---:|---|']
for protocol in ['reconstruction','heldout']:
 result=read(f'20261027_wriva_depth_{protocol}_routing_v1/RESULTS.json')
 if not result:lines.append(f'| {protocol} | pending | | | | | | pending |');continue
 for arm,row in result['arms'].items():
  if row['status']!='complete':lines.append(f'| {protocol} | {arm} | | | | | | pending |');continue
  gate=result['comparisons'].get(arm,{}).get('qualified_for_confirmation')
  lines.append(f"| {protocol} | {arm} | {metrics(row['aggregate'])} | {row['audit']['final_count']} | {'reference' if gate is None else 'pass' if gate else 'fail'} |")
lines+=['','## Frozen routing contrast replication','',
'| Capture | Initial seed | Protocol | Native depth output | Coupled | Separate all | Shape frozen | Shape vs separate all |','|---|---:|---|---:|---:|---:|---:|---:|']
routing=read('WRIVA_DEPTH_ROUTING_CONFIRMATION.json')
if routing:
 for row in routing['cases']:
  prefix=f"| {row['capture']} | {row['training_seed']} | {row['protocol']} | "
  if row['status']!='complete':lines.append(prefix+'pending | pending | pending | pending | pending |');continue
  a=row['metrics'];values=' | '.join(f"{a[key]['dreamsim']:.8f}" for key in ['stock_depth_output','depth_001','separate_all_001','shape_frozen_001'])
  lines.append(prefix+values+f" | {row['shape_vs_separate_all_percent']:+.2f}% |")
lines+=['','## Initialization controls','',
'All arms start with50,000 primitives and retain native RGB photometry/density control. Geometry and optional RGB are used only at initialization, not as added losses. These are conventional baseline controls.','',
'| Protocol | Arm | DreamSim | PSNR | SSIM | LPIPS | Final Gaussians | All-reference per-view gate |','|---|---|---:|---:|---:|---:|---:|---|']
for protocol in ['reconstruction','heldout']:
 result=read(f'20261027_wriva_geometry_init_{protocol}_v1/RESULTS.json')
 if not result:lines.append(f'| {protocol} | pending | | | | | | pending |');continue
 for arm,row in result['arms'].items():
  if row['status']!='complete':lines.append(f'| {protocol} | {arm} | | | | | | pending |');continue
  gate=result['comparisons'].get(arm,{}).get('qualified_for_confirmation')
  lines.append(f"| {protocol} | {arm} | {metrics(row['aggregate'])} | {row['audit']['final_count']} | {'reference' if gate is None else 'pass' if gate else 'fail'} |")
lines+=['','## Observed-ray empty-space training control','',
'All arms compute the same training-ray density graph with native RGB rendering. Weights are zero, 0.0001 and 0.001. These runs share initial tensors but do not share a saved post-warmup state; pre-guidance divergence prevents a clean causal interpretation. Reconstruction arms ran on A6000 and held-out arms on A40.','',
'| Protocol | Arm | DreamSim | PSNR | SSIM | LPIPS | Final Gaussians | All-reference gate |','|---|---|---:|---:|---:|---:|---:|---|']
for protocol in ['reconstruction','heldout']:
 result=read(f'20261027_wriva_free_space_{protocol}_v1/RESULTS.json')
 if not result:continue
 for arm,row in result['arms'].items():
  if row['status']!='complete':continue
  gate=result['comparisons'].get(arm,{}).get('qualified_for_confirmation')
  lines.append(f"| {protocol} | {arm} | {metrics(row['aggregate'])} | {row['audit']['final_count']} | {'reference' if gate is None else 'pass' if gate else 'fail'} |")
lines+=['','## Frozen camera-clearance diagnostic','',
'Opacity masking uses training-derived camera radii without optimizer updates. Baseline pixels, DreamSim parameter hashes and restored Gaussian tensors are checked. This is a diagnostic, not a geometry-accuracy or compression result.','',
'| Field | Variant | DreamSim | PSNR | SSIM | LPIPS | Suppressed | Gate versus unmodified field |','|---|---|---:|---:|---:|---:|---:|---|']
clearance=read('20261027_camera_clearance_screen_v1/RESULTS.json')
if clearance:
 for name,case in clearance['cases'].items():
  for arm,row in case['variants'].items():
   gate=row['gate'];lines.append(f"| {name} | {arm} | {metrics(row['aggregate'])} | {row['suppressed_gaussians']} | {'reference' if gate is None else 'pass' if gate['pass_gate'] else 'fail'} |")
lines+=['','## Locked held-out camera-clearance confirmation','',
'The unguarded quarter-radius opacity mask is frozen across all four additional fields. No optimizer updates or per-image threshold selection. Original baseline predictions and metric parameters match.','',
'| Field | Variant | DreamSim | PSNR | SSIM | LPIPS | Suppressed | Original per-view gate |','|---|---|---:|---:|---:|---:|---:|---|']
clearance_confirmation=read('20261028_camera_clearance_confirmation_v1/RESULTS.json')
if clearance_confirmation:
 for name,case in clearance_confirmation['cases'].items():
  for arm,row in case['variants'].items():
   gate=row['gate'];lines.append(f"| {name} | {arm} | {metrics(row['aggregate'])} | {row['suppressed_gaussians']} | {'reference' if gate is None else 'pass' if gate['pass_gate'] else 'fail'} |")
lines+=['','## Shared-state empty-space validation study','',
'Preregistered same-A6000 forks restore the complete native step1000 state before updates1001–29999. All four arms and both true initial seeds are retained in each protocol. Two disabled forks measure residual CUDA trajectory differences. Missing/failed rows remain explicit; complete rows report saved validation metrics.','',
'| Case | Arm | DreamSim | PSNR | SSIM | LPIPS | Gaussians | Gates versus both disabled forks |','|---|---|---:|---:|---:|---:|---:|---|']
paired=read('20261028_paired_free_space_v1/RESULTS.json')
if paired:
 for case in paired['cases']:
  for arm,row in case['arms'].items():
   prefix=f"| {case['name']} | {arm} | "
   if row['status']!='complete':lines.append(prefix+'pending/failed | | | | | pending |');continue
   gate=case['comparisons'].get(arm)
   label='reference' if arm.startswith('disabled') else 'pending' if gate is None else 'pass' if gate['both_paired_gates_passed'] else 'fail'
   lines.append(prefix+metrics(row['aggregate'])+f" | {row['final_count']} | {label} |")
lines+=['','## Canonical original-component full-training discovery','',
'Native, disabled FSGR, saliency-L1-only and saliency-ADC-only completed30k training on t02 seed42 under both protocols. These are separate full-from-scratch trajectories on A6000, not shared-prefix forks. Large native/disabled dense variation prevents single-run causal attribution. Feature-only/Full30k remain incomplete; their601-step canaries are not endpoint-quality results.','',
'| Protocol | Arm | DreamSim | PSNR | SSIM | LPIPS | Gaussians |','|---|---|---:|---:|---:|---:|---:|']
components=read('20261028_wriva_original_components_v2/CHEAP_FULL_RESULTS.json')
if components:
 for row in components['rows']:
  task=row['task']
  if row['status']!='complete':lines.append(f"| {task['protocol']} | {task['arm']} | pending/failed | | | | |");continue
  lines.append(f"| {task['protocol']} | {task['arm']} | {metrics(row['aggregate'])} | {row['final_gaussians']} |")
lines+=['','No pooled significance claim is made across correlated views or captures of the same campus. Mean improvement does not erase failed per-view checks. Gaussian counts vary; update-matched results do not establish time efficiency. Historical GPU assignments differ between several old and fresh controls; those differences cannot isolate training variability or render-channel effects.','']
(here/'results.md').write_text('\n'.join(lines))
(here/'results_sources.json').write_text(json.dumps({'metric_artifact_sha256':inputs,'builder_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'reporting_test_scored':False},indent=2)+'\n')
print(here/'results.md')
