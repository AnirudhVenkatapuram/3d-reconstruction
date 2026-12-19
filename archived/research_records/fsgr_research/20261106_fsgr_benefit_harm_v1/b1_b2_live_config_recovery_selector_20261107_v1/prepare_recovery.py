"""Prepare failed-row-only CPU recovery, once original Slurm audit is terminal."""
import hashlib,json,subprocess
from pathlib import Path
from select_failures import TASKS,select
HERE=Path(__file__).resolve().parent;BASE=HERE.parent
ORIGINAL=BASE/'b1_b2_live_config_cpu_audit_20261107_v3/AUDIT_22621258'
SOURCE=BASE/'b1_b2_live_config_cpu_audit_20261107_v4'
DEST=BASE/'b1_b2_live_config_failed_recovery_20261107_v1'
def sha(data):return hashlib.sha256(data).hexdigest()
def save(path,obj):
 with path.open('x') as f:json.dump(obj,f,sort_keys=True,indent=2);f.write('\n')
def rewrite_spec(spec,task,source,dest,guard_sha):
    spec=dict(spec);pins=dict(spec['source_and_input_sha256']);old=str((source/'worker_guard.py').resolve());new=str((dest/'worker_guard.py').resolve())
    if pins.pop(old,None)!=guard_sha:raise ValueError('source worker guard pin')
    pins[new]=guard_sha;run=dest/'RUN_INPUT'/task
    spec.update(source_and_input_sha256=pins,output_dir=str(run),legacy_constructor_output_dir=str(run/'legacy_worker'))
    return spec

def main():
    if DEST.exists():raise FileExistsError('recovery destination exists')
    acct=subprocess.run(['sacct','-X','-j','22621258','--noheader','--parsable2','--format=JobID,State,ExitCode'],check=True,capture_output=True,text=True).stdout
    lines=[x.split('|') for x in acct.splitlines() if x.strip()];matches=[x for x in lines if x[0]=='22621258']
    if len(matches)!=1:raise ValueError('ambiguous Slurm accounting')
    state,code=matches[0][1:3]
    raw=(ORIGINAL/'events.jsonl').read_bytes();events=[json.loads(x) for x in raw.splitlines()]
    journals={t:(ORIGINAL/(t+'.jsonl')).read_bytes() if (ORIGINAL/(t+'.jsonl')).exists() else None for t in TASKS}
    selection=select(events,journals,state,code)
    if not selection['failures']:raise ValueError('no failed rows to recover')
    # Verify all immutable v4 candidate sources and inputs before using them.
    subprocess.run(['sha256sum','-c','LOCK.sha256'],cwd=SOURCE,check=True,capture_output=True,text=True)
    subprocess.run(['sha256sum','-c','SOURCE_PINS.sha256'],cwd=SOURCE,check=True,capture_output=True,text=True)
    source_manifest=json.loads((SOURCE/'AUDIT_INPUTS.json').read_text());guard=(SOURCE/'worker_guard.py').read_bytes();guard_sha=sha(guard)
    for task in selection['failures']:
        e=source_manifest[task]
        if sha(Path(e['path']).read_bytes())!=e['sha256']:raise ValueError('source row spec hash')
    DEST.mkdir();(DEST/'row_specs').mkdir()
    files=('row.py','audit_bridge.py','worker_guard.py','matrix.py','compare.py','test_audit.py','test_private_import.py','SOURCE_PINS.sha256')
    for name in files:(DEST/name).write_bytes((SOURCE/name).read_bytes())
    inputs={}
    for task in selection['failures']:
        e=source_manifest[task];spec=rewrite_spec(json.loads(Path(e['path']).read_text()),task,SOURCE,DEST,guard_sha)
        path=DEST/'row_specs'/(task+'.json');save(path,spec);inputs[task]={'path':str(path),'sha256':sha(path.read_bytes())}
    save(DEST/'AUDIT_INPUTS.json',inputs);manifest_sha=sha((DEST/'AUDIT_INPUTS.json').read_bytes())
    p=DEST/'matrix.py';s=p.read_text();s=s.replace("MANIFEST_SHA256='a99ab5565e6172da7d23077abc4829b3120017bc9b56e3d59ad8f56b7795012c'",f"MANIFEST_SHA256='{manifest_sha}'")
    old="TASKS=[f'{c}_s{s}_{a}' for c in ('t02','t04') for s in (42,43) for a in ('N','Z','C00','C10','C01','C11')]"
    if old not in s:raise ValueError('source matrix template changed')
    s=s.replace(old,'TASKS='+repr(selection['failures']));p.write_text(s)
    slurm=(SOURCE/'audit.slurm').read_text().replace(str(SOURCE),str(DEST));(DEST/'audit.slurm').write_text(slurm)
    selection['original_events_sha256']=sha(raw);selection['source_repair_lock_sha256']=sha((SOURCE/'LOCK.sha256').read_bytes());selection['recovery_manifest_sha256']=manifest_sha;selection['slurm_accounting']=acct;save(DEST/'SELECTION.json',selection)
    # Completion receipt and source pins are independently reviewable; no submission.
    paths=[p for p in DEST.iterdir() if p.is_file() and p.name!='LOCK.sha256']+list((DEST/'row_specs').glob('*.json'))
    (DEST/'LOCK.sha256').write_text(''.join(f'{sha(p.read_bytes())}  {p.relative_to(DEST)}\n' for p in sorted(paths)))
    print(json.dumps({'status':'PREPARED_NOT_SUBMITTED','failed_rows':selection['failures'],'manifest_sha256':manifest_sha}))
if __name__=='__main__':main()
