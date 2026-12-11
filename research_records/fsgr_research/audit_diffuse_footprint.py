"""Audit native capacity oracles before implementing a diffuse-footprint head."""
from pathlib import Path
import json,subprocess,sys,math
run=Path(sys.argv[1]);root=run.parent
p=subprocess.run([sys.executable,str(root/'audit_attribute_training.py'),str(run)],capture_output=True,text=True)
(run/'native_integrity.out').write_text(p.stdout);(run/'native_integrity.err').write_text(p.stderr);p.check_returncode()
report=json.loads((run/'completion_audit.json').read_text())
base=json.loads((run/'audit/val.json').read_text());baseline={row['image_stem']:row['dreamsim'] for row in base['per_image']}
references={name:json.loads((run/name/'val.json').read_text())['aggregate']['dreamsim'] for name in ['full_native_reference','anchored_reference']}
strongest=min(references.values());full=json.loads((run/'full_native_reference/training.json').read_text())['trainable_parameters']
checks={};qualified=[]
for name in ['native_7_warm','native_11_warm']:
 path=run/name/'val.json'
 if not path.exists():continue
 d=json.loads(path.read_text());score=d['aggregate']['dreamsim'];values={row['image_stem']:row['dreamsim'] for row in d['per_image']}
 parameters=json.loads((run/name/'training.json').read_text())['trainable_parameters']
 c={'finite_scores':math.isfinite(score) and all(math.isfinite(v) for v in values.values()),
 'within_strongest_full_appearance_control_1pct':score<=1.01*strongest,
 'retains_95pct_of_control_improvement':base['aggregate']['dreamsim']-score>=.95*(base['aggregate']['dreamsim']-strongest),
 'at_least_4_of_5_views_improve':sum(values[key]<baseline[key] for key in baseline)>=4,
 'no_large_per_view_regression':all(values[key]<=1.05*baseline[key]+.001 for key in baseline),
 'at_most_quarter_full_native_active_parameters':4*parameters<=full}
 checks[name]=c
 if all(c.values()) and report['complete']:qualified.append({'variant':name,'validation_dreamsim':score,'trainable_parameters':parameters})
report['capacity_oracle']={'checks':checks,'quality_references':references,'selected_candidate':min(qualified,key=lambda row:row['trainable_parameters']) if qualified else None}
report['go_to_replication']=False
report['note']='Native capacity oracle only. A qualified subset may justify implementing an efficient diffuse-footprint head, but establishes neither architectural novelty nor a speedup. All original quality thresholds remain fixed.'
(run/'completion_audit.json').write_text(json.dumps(report,indent=2)+'\n')
(run/'STATUS.md').write_text(('Native capacity controls and integrity checks completed.' if report['complete'] else 'Native capacity controls have failed/incomplete integrity checks.')+'\n\nQualified capacity candidate: '+str(report['capacity_oracle']['selected_candidate'])+'. See completion_audit.json, RESULTS.md and VALIDATION_SENSITIVITY.md. No automatic replication or positive architecture claim.\n')
print(json.dumps(report,indent=2))
if not report['complete']:raise SystemExit(1)
