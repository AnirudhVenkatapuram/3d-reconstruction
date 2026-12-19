import json,os,subprocess,hashlib
from pathlib import Path
root=Path(__file__).resolve().parent;path=root/'AUDIT_22635010/events.jsonl'
rows=[json.loads(x) for x in path.read_text().splitlines()] if path.exists() else []
ends=[x for x in rows if x.get('event')=='END_ROW'];finish=[x for x in rows if x.get('event')=='END'];fail=[x for x in ends if x.get('returncode')!=0 or x.get('both_repeats_complete') is not True]
a=subprocess.run(['sacct','-X','-j','22635010','--format=JobID,State,ExitCode,Elapsed','--parsable2'],capture_output=True,text=True).stdout
status='PASS_OLD_MATRIX_ONLY' if len(ends)==24 and not fail and len(finish)==1 and finish[0].get('failures')==0 and '|COMPLETED|0:0|' in a else 'FAIL_OR_INCOMPLETE'
record={'status':status,'rows_completed':len(ends),'repeat_comparisons_passed':sum(2 for x in ends if x.get('returncode')==0 and x.get('both_repeats_complete') is True),'failed_rows':fail,'end':finish,'events_sha256':hashlib.sha256(path.read_bytes()).hexdigest() if path.exists() else None,'accounting':a,'collector_job':os.environ.get('SLURM_JOB_ID'),'scope':'old C01 matrix and old sources only, not current CS or centered-map integration'}
p=root/'MATRIX_RECEIPT_22635010.json'
with p.open('x') as f:json.dump(record,f,indent=2,sort_keys=True);f.write('\n');f.flush();os.fsync(f.fileno())
