"""Metadata-only selector; no quality data or job submission."""
import hashlib,json
from pathlib import Path
TASKS={f'{c}_s{s}_{a}' for c in ('t02','t04') for s in (42,43) for a in ('N','Z','C00','C10','C01','C11')}
def digest(data):return hashlib.sha256(data).hexdigest()
def select(events,journals,job_state,exit_code):
    if job_state not in ('COMPLETED','FAILED','TIMEOUT','OUT_OF_MEMORY','CANCELLED','NODE_FAIL') or not isinstance(exit_code,str):raise ValueError('job is not terminal')
    if not isinstance(events,list) or len(events)!=49 or events[-1].get('event')!='END' or events[-1].get('rows')!=24 or events[-1].get('status')!='DRAFT_ONLY':raise ValueError('incomplete matrix')
    seen=set();failed=[];details={}
    for i in range(0,48,2):
        start,end=events[i:i+2];task=start.get('task')
        if start.get('event')!='START' or task not in TASKS or task in seen or end.get('event')!='END_ROW' or end.get('task')!=task:raise ValueError('incomplete, duplicate or mismatched row')
        seen.add(task);raw=journals.get(task);last=None
        if raw is not None:
            lines=raw.splitlines()
            try:last=json.loads(lines[-1]) if lines else None
            except (ValueError,IndexError):pass
        success=end.get('returncode')==0 and end.get('journal_complete') is True and last=={'event':'END','status':'PASS_AUDIT_NOT_RELEASE'}
        if not success:failed.append(task)
        details[task]={'passed':success,'end_row':end,'journal_sha256':digest(raw) if raw is not None else None,'journal_terminal':last}
    if seen!=TASKS or events[-1].get('failures')!=len(failed):raise ValueError('matrix aggregate mismatch')
    return {'status':'RECOVERY_SELECTION_ONLY_NOT_RELEASE','original_job':'22621258','original_job_state':job_state,'original_exit_code':exit_code,'failures':sorted(failed),'all_rows':details}
