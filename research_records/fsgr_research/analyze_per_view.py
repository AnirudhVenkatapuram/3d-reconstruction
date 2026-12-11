"""Report validation aggregate sensitivity without changing the selection split."""
from pathlib import Path
import json,sys,datetime,csv
run=Path(sys.argv[1]);spec=json.loads((run/'spec.json').read_text())
base=json.loads((run/'audit/val.json').read_text())['per_image']
base={row['image_stem']:row['dreamsim'] for row in base}
rows=[]
for name in spec['variants']:
 path=run/name/'val.json'
 if not path.exists():continue
 values={row['image_stem']:row['dreamsim'] for row in json.loads(path.read_text())['per_image']}
 assert set(values)==set(base)
 improvements={key:base[key]-values[key] for key in base}
 total=sum(improvements.values())
 largest=max(improvements,key=improvements.get)
 loo=[sum(values[key] for key in values if key!=omit)/(len(values)-1) for omit in values]
 rows.append({'variant':name,'mean_dreamsim':sum(values.values())/len(values),
 'per_view_dreamsim':values,'per_view_improvement_from_base':improvements,
 'improved_views':sum(x>0 for x in improvements.values()),'view_count':len(values),
 'largest_improvement_view':largest,
 'largest_view_fraction_of_total_improvement':improvements[largest]/total if total>0 else None,
 'leave_one_out_mean_range':[min(loo),max(loo)]})
report={'created_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),
 'note':'Sensitivity diagnostic only; original validation mean remains the selection metric. Post-hoc swaps are not retrained ablations. This does not use final test metrics.',
 'baseline_per_view':base,'variants':rows}
(run/'per_view_validation.json').write_text(json.dumps(report,indent=2)+'\n')
lines=['# Validation sensitivity','','The original validation mean remains the selection metric. Per-view deltas diagnose concentrated gains; they do not introduce a new split or establish independent-scene evidence.','','| Variant | Mean DreamSim | Improved views | Largest gain view | Share of summed gain |','|---|---:|---:|---|---:|']
for row in rows:
 share=row['largest_view_fraction_of_total_improvement']
 lines.append(f"| {row['variant']} | {row['mean_dreamsim']:.7f} | {row['improved_views']}/{row['view_count']} | {row['largest_improvement_view']} | {'—' if share is None else f'{share:.1%}'} |")
lines+=['','Shares can exceed100% when regressions on other views offset the largest improvement. Leave-one-out means and all per-view scores are saved in per_view_validation.json. These diagnostics do not establish generalization or statistical significance.']
(run/'VALIDATION_SENSITIVITY.md').write_text('\n'.join(lines)+'\n')
print('\n'.join(lines))
