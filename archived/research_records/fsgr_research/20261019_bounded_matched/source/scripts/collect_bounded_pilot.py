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
