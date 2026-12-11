"""Validation-only discovery report; never changes gates or reporting tests."""
from pathlib import Path
import csv
import hashlib
import json
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'github/jhapl-nerf/fsgr/scripts'))
from collect_depth_control import collect
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

root=Path(__file__).resolve().parent
studies={};rows=[];complete=True
for protocol in ('reconstruction','heldout'):
 for version in ('v1','v2'):
  run=root/f'20261027_wriva_depth_{protocol}_{version}'
  result=collect(run);spec=json.loads((run/'spec.json').read_text())
  complete &= result['status']=='complete_validation_discovery'
  studies[f'{protocol}_{version}']={'result':result,'spec':spec}
  for arm,data in result['arms'].items():
   if data['status']!='complete':continue
   metrics=json.loads((run/arm/'validation/metrics_dreamsim.json').read_text())
   for row in metrics['per_image']:
    rows.append(dict(protocol=protocol,policy=result['confidence_policy'],arm=arm,**row))
report={'status':'complete' if complete else 'incomplete','split':'validation','reporting_test_scored':False,
 'positive_method_claim':False,'captures':['t02'],'training_seeds':[42],'studies':studies,
 'interpretation':'A mean gain that fails per-view preservation is a diagnostic candidate, not a robustness pass. Confidence filtering and high weights are retained as negative controls.'}
(root/'WRIVA_DEPTH_DISCOVERY.json').write_text(json.dumps(report,indent=2)+'\n')
keys=sorted(set().union(*(row.keys() for row in rows)))
with (root/'WRIVA_DEPTH_PER_VIEW.csv').open('w') as stream:
 w=csv.DictWriter(stream,fieldnames=keys);w.writeheader();w.writerows(rows)
lines=['# WRIVA expected-depth discovery','',
'Fixed WRIVA poses, t02, true initial training seed42, matched native 30k recipe and density control. DreamSim is lower-is-better. These are validation results; reporting-test scores have not been used. All geometric variants are inspired controls, not full DNGaussian or VGGS reproductions.','',
'| Protocol | Mask | Weight | DreamSim | vs native depth output | vs stronger native33k | Per-view gate passed against all references |','|---|---|---:|---:|---:|---:|---|']
fig,axes=plt.subplots(1,2,figsize=(11,4.2),layout='constrained')
for ax,protocol in zip(axes,('reconstruction','heldout')):
 for version,color in [('v1','#3076aa'),('v2','#c16c22')]:
  item=studies[f'{protocol}_{version}'];result=item['result'];xs=[];ys=[]
  for arm,weight in [('depth_001',.001),('depth_01',.01)]:
   data=result['arms'][arm]
   if data['status']!='complete':continue
   gate=result['comparisons'].get(arm)
   ds=data['aggregate']['dreamsim'];xs.append(weight);ys.append(ds)
   native_ds=result['arms']['stock_depth_output']['aggregate']['dreamsim']
   strong=json.loads(Path(item['spec']['strong_native_validation']).read_text())['aggregate']['dreamsim']
   lines.append(f"| {protocol} | {result['confidence_policy']} | {weight:g} | {ds:.8f} | {(ds/native_ds-1)*100:+.2f}% | {(ds/strong-1)*100:+.2f}% | {gate['qualified_for_confirmation'] if gate else 'pending'} |")
  if xs:ax.plot(xs,ys,'o-',color=color,label=result['confidence_policy'])
 spec=studies[f'{protocol}_v1']['spec'];base=studies[f'{protocol}_v1']['result']['arms']['stock_depth_output']['aggregate']['dreamsim']
 strong=json.loads(Path(spec['strong_native_validation']).read_text())['aggregate']['dreamsim']
 ax.axhline(base,color='#777777',ls=':',label='Native with depth output,30k')
 ax.axhline(strong,color='#111111',ls='--',label='Stronger native,33k')
 ax.set_xscale('log');ax.set_xticks([.001,.01],['0.001','0.01']);ax.set_xlabel('Depth loss weight');ax.set_ylabel('Validation DreamSim (lower is better)');ax.set_title(protocol);ax.grid(alpha=.2)
axes[1].legend(fontsize=8)
(root/'figures').mkdir(exist_ok=True)
for suffix in ('png','pdf'):fig.savefig(root/f'figures/wriva_depth_discovery.{suffix}',dpi=180)
plt.close(fig)
lines+=['','Status: '+report['status'],
 '', 'The reconstruction protocol intentionally trains on its validation images; the held-out protocol excludes every validation and reporting-test image from both training and the teacher. The same validation image identities are used across the two protocols.',
 '', 'The unchanged per-view gate is evaluated separately from mean gains. Large regressions, including moving-person views, remain in every aggregate. Five validation views in one capture cannot establish robustness. Confirmation must freeze weight and confidence policy before scoring t04 or a fresh initial training seed. t02 and t04 are captures of the same campus, not independent sites.',
 '', 'Blinded review: [dense](20261027_geometry_review_pilot/reconstruction/human_review/index.html), [held-out](20261027_geometry_review_pilot/heldout/human_review/index.html). No human ratings have been supplied.',
 '', 'Method attribution: [DNGaussian](https://arxiv.org/abs/2403.06912), [VGGS](https://ojs.aaai.org/index.php/AAAI/article/view/38074).', '']
(root/'WRIVA_DEPTH_DISCOVERY.md').write_text('\n'.join(lines))
(root/'figures/wriva_depth_discovery_source.json').write_text(json.dumps({'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'report_sha256':hashlib.sha256((root/'WRIVA_DEPTH_DISCOVERY.json').read_bytes()).hexdigest()},indent=2)+'\n')
print(report['status'])
