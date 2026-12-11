"""Report every pilot branch; select on validation, never final test values."""
import csv
import datetime
import json
from pathlib import Path
import subprocess
import sys

run=Path(sys.argv[1]);spec=json.loads((run/'spec.json').read_text());rows=[]
for name in ['audit']+list(spec['variants']):
    row={'variant':name,'val_dreamsim':None,'test_dreamsim':None,'test_psnr':None,'test_lpips':None,'parameters':0,'seconds':0,'peak_cuda_bytes':0}
    for split in ['val','test']:
        path=run/name/(split+'.json')
        if path.exists():
            data=json.loads(path.read_text());a=data['aggregate']
            row[split+'_dreamsim']=a.get('dreamsim')
            if split=='test':row['test_psnr']=a['psnr'];row['test_lpips']=a['lpips']
    path=run/name/'training.json'
    if path.exists():
        d=json.loads(path.read_text());row.update(parameters=d['trainable_parameters'],seconds=d['seconds'],peak_cuda_bytes=d['peak_cuda_bytes'])
    rows.append(row)
with (run/'comparison.csv').open('w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
complete=[r for r in rows[1:] if r['val_dreamsim'] is not None]
best=min(complete,key=lambda r:r['val_dreamsim']) if complete else None
decision={'created_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'best_on_validation':best,
    'go_to_replication':False,'reason':'Pilot incomplete or no robust validation advantage'}
base=rows[0];control=next(r for r in rows if r['variant']=='dense_photo')
if best and base['val_dreamsim'] is not None and control['val_dreamsim'] is not None:
    decision['go_to_replication']=(best['variant'] not in ['dense_photo','utility_sparse_photo'] and
        best['val_dreamsim']<.98*min(base['val_dreamsim'],control['val_dreamsim']))
    decision['reason']='Replicate only if guided adapter beats base and matched photo control by >=2% on validation; one scene is exploratory.'
if spec.get('study')=='spatial_haar':
    by_name={r['variant']:r for r in rows}
    candidate=by_name['adaptive_photo']
    required=['audit','dense_photo','global_photo','coarse_photo','uniform_photo','random_refined_photo','adaptive_photo']
    complete=all(by_name[n]['val_dreamsim'] is not None for n in required)
    checks={}
    if complete:
        score=candidate['val_dreamsim']
        checks={'improves_base_2pct':score<.98*base['val_dreamsim'],
            'within_dense_1pct':score<=1.01*control['val_dreamsim'],
            'within_uniform_1pct':score<=1.01*by_name['uniform_photo']['val_dreamsim'],
            'beats_global_1pct':score<.99*by_name['global_photo']['val_dreamsim'],
            'beats_coarse_1pct':score<.99*by_name['coarse_photo']['val_dreamsim'],
            'beats_random_1pct':score<.99*by_name['random_refined_photo']['val_dreamsim'],
            'reduces_trainable_parameters_100x':100*candidate['parameters']<=control['parameters']}
    decision.update(best_on_validation=best,selected_candidate=candidate,
        go_to_replication=bool(checks) and all(checks.values()),checks=checks,
        reason='Spatial allocation must improve base, preserve dense/uniform quality, beat global/coarse/random controls, and reduce learned capacity. Validation only.')
if spec.get('study') in ['appearance_controls','attribute_interventions','attribute_training','footprint_history']:
    decision.update(go_to_replication=False,
        reason='Diagnostic controls/interventions only. No automatic architecture replication from this study.')
if spec.get('study')=='footprint':
    by_name={row['variant']:row for row in rows}
    required=['audit','full_native_reference','anchored_reference','resumed_8','native_restart_8',
              'footprint_2','footprint_4','footprint_8']
    complete=all(by_name[name]['val_dreamsim'] is not None for name in required)
    complete=complete and all((run/name/'training.json').exists() for name in required if name!='audit')
    qualified=[];checks={};reference=None
    if complete:
        reference=min((by_name[name] for name in ['full_native_reference','anchored_reference',
                      'resumed_8','native_restart_8','footprint_8']),key=lambda row:row['val_dreamsim'])
        baseline={row['image_stem']:row['dreamsim'] for row in json.loads((run/'audit/val.json').read_text())['per_image']}
        for name in ['footprint_2','footprint_4']:
            candidate=by_name[name]
            values={row['image_stem']:row['dreamsim'] for row in json.loads((run/name/'val.json').read_text())['per_image']}
            check={'within_strongest_control_1pct':candidate['val_dreamsim']<=1.01*reference['val_dreamsim'],
                'retains_95pct_of_control_improvement':base['val_dreamsim']-candidate['val_dreamsim']>=.95*(base['val_dreamsim']-reference['val_dreamsim']),
                'at_least_4_of_5_views_improve':sum(values[key]<baseline[key] for key in baseline)>=4,
                'no_large_per_view_regression':all(values[key]<=1.05*baseline[key]+.001 for key in baseline),
                'at_most_half_eight_parameter_capacity':candidate['parameters']*2<=by_name['footprint_8']['parameters']}
            checks[name]=check
            if all(check.values()):qualified.append(candidate)
    selected=min(qualified,key=lambda row:row['parameters']) if qualified else None
    decision.update(go_to_replication=False,go_to_architecture_investigation=selected is not None,
        selected_candidate=selected,quality_reference=reference,checks=checks,
        reason='Finite footprint pilot. Select the smallest qualified model using validation quality, per-view regressions and capacity; no automatic replication or novelty claim. Native restart/export/Jacobian integrity is audited separately.')
(run/'decision.json').write_text(json.dumps(decision,indent=2)+'\n')
ids=json.loads((run/'submission.json').read_text())['jobs'];account=subprocess.run(['sacct','-X','-j',','.join(ids.values()),'--format=JobID,JobName%35,State,ExitCode','-P'],capture_output=True,text=True).stdout
lines=['# Bounded appearance pilot','',datetime.datetime.now(datetime.timezone.utc).isoformat(),'',
    '| Variant | Validation DreamSim ↓ | Test DreamSim ↓ | Test PSNR ↑ | Trainable parameters | Adaptation seconds |',
    '|---|---:|---:|---:|---:|---:|']
def fmt(v):return '—' if v is None else f'{v:.5f}'
for row in rows:lines.append('| '+' | '.join([row['variant'],fmt(row['val_dreamsim']),fmt(row['test_dreamsim']),fmt(row['test_psnr']),str(row['parameters']),fmt(row['seconds'])])+' |')
lines+=['','Selection uses validation only. Dense recreation view overlap is intentional. The frozen base remains in deployment; sparse adapter bytes are not compression savings. Costs exclude the shared base-training/allocation cost, which must be included in a final system comparison.','',json.dumps(decision,indent=2),'','```text',account.rstrip(),'```']
(run/'RESULTS.md').write_text('\n'.join(lines)+'\n')
print('\n'.join(lines))
