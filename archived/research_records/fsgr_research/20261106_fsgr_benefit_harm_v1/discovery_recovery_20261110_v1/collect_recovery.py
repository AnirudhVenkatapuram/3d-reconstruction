"""Add the authorized recovery to a derived analysis; retain original attempt."""
import csv,importlib.util,json,os,subprocess
from pathlib import Path
R=Path(__file__).resolve().parent;B=R.parent
A=B/'discovery_completion_audit_20261107_v1'
spec=importlib.util.spec_from_file_location('original_audit',A/'collect.py')
audit=importlib.util.module_from_spec(spec);spec.loader.exec_module(audit)
original=json.loads((A/'DISCOVERY_AUDIT.json').read_text())
manifest=json.loads(audit.MANIFEST.read_text())
recovery=json.loads((R/'RECOVERY_SPEC.json').read_text())
row=manifest['rows'][42].copy();row['output_dir']=recovery['output_dir']
out=Path(row['output_dir'])
accounting=subprocess.check_output(['sacct','-X','-j','22766008',
    '--format=JobID,State,ExitCode,ElapsedRaw,AllocTRES','-P'],text=True)
accounts=list(csv.DictReader(accounting.splitlines(),delimiter='|'))
account=next(x for x in accounts if x['JobID']=='22766008')
entry={k:row[k] for k in ('index','task_id','capture','seed','repeat','arm','context')}
entry.update(output_dir=str(out),accounting=account,status='FAIL_OR_MISSING',
             recovery_of='22644544_42')
try:
    if (account['State'],account['ExitCode'])!=('COMPLETED','0:0'):
        raise RuntimeError('recovery not COMPLETED 0:0')
    train=json.loads((out/'training_receipt.json').read_text())
    score=json.loads((out/'evaluation_summary.json').read_text())
    if train['row']!=row or train['step']!=29999 or train['status']!='TRAIN_COMPLETE' or not train['saved_before_evaluation']:
        raise RuntimeError('training receipt identity')
    ck=Path(train['checkpoint']['path']);side=out/'sidecar.pt'
    if not ck.resolve().is_relative_to(out.resolve()) or audit.sha(ck)!=train['checkpoint']['sha256'] or audit.sha(side)!=train['sidecar_sha256']:
        raise RuntimeError('checkpoint or sidecar identity')
    split=json.loads(Path('/scratch/qzf7nj/wriva/paper1_v2/splits/t04/heldout/100/transforms.json').read_text())
    audit.validate_summary(score,{Path(x).stem for x in split['val_filenames']})
    if score['gaussian_count']!=train['gaussian_count']:raise RuntimeError('population mismatch')
    entry.update(status='PASS_VALIDATED_OUTPUT',metrics={k:score[k] for k in
      ('dreamsim_mean','worst_20_percent_dreamsim','psnr','ssim','lpips','gaussian_count')},
      per_view=score['per_view'],checkpoint_sha256=train['checkpoint']['sha256'],
      sidecar_sha256=train['sidecar_sha256'])
except Exception as e:
    entry['error']=repr(e)
rows=[dict(x) for x in original['rows']];rows[42]=entry
result={'status':'ALL_44_ENDPOINTS_WITH_ONE_RECOVERY' if all(x['status']=='PASS_VALIDATED_OUTPUT' for x in rows) else 'INCOMPLETE_OR_FAILED',
        'original_audit_sha256':audit.sha(A/'DISCOVERY_AUDIT.json'),
        'original_failed_attempt':original['rows'][42],'recovery_attempt':entry,
        'rows':rows,'prespecified_discovery_contrasts':audit.contrasts(rows),
        'attempts':45,'collector_job_id':os.environ.get('SLURM_JOB_ID'),
        'limits':original['limitations']}
with (R/'RECOVERED_DISCOVERY_AUDIT.json').open('x') as f:json.dump(result,f,indent=2,allow_nan=False)
print(result['status']);print(json.dumps(result['prespecified_discovery_contrasts'],indent=2))
