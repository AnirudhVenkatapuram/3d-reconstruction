"""Read-only reconciliation of 24 original and 8 recovery config journals."""
import copy,hashlib,json
from pathlib import Path
ROOT=Path(__file__).resolve().parent.parent
WORKSPACE=ROOT.parents[2]
MASTER=ROOT/'b1_master_20261107_v2';JOIN=MASTER/'LIVE_CONFIG_JOIN_22621258_22623410.json';BASELINE=MASTER/'FULL_CONFIG_RECEIPT_22617004.json'
ORIG=ROOT/'b1_b2_live_config_cpu_audit_20261107_v3/AUDIT_22621258';REC=ROOT/'b1_b2_live_config_failed_recovery_20261107_v1/AUDIT_22623410'
TASKS={f'{c}_s{s}_{a}' for c in ('t02','t04') for s in (42,43) for a in ('N','Z','C00','C10','C01','C11')}
SELECTION=ROOT/'b1_b2_live_config_failed_recovery_20261107_v1/SELECTION.json'
N_Z={t for t in TASKS if t.rsplit('_',1)[1] in ('N','Z')};C=TASKS-N_Z
PROVIDERS={'C':'9ed79e4c8f674ba52ab61510790781cc8bc0da0c316aa286631917d0e01a04c3','NZ':'5196184eb1cfd8c86c14c2a4d5329af2c27cd8d085440acc92519b43f51a9c59'}
def sha(raw):return hashlib.sha256(raw).hexdigest()
def events(path):return [json.loads(x) for x in path.read_bytes().splitlines()]
def matrix(path,tasks,failures):
    xs=events(path/'events.jsonl')
    if len(xs)!=2*len(tasks)+1 or xs[-1]!={'event':'END','rows':len(tasks),'failures':failures,'status':'DRAFT_ONLY'}:raise ValueError('matrix completion')
    d={}
    for i in range(0,len(xs)-1,2):
        start,end=xs[i:i+2];t=start.get('task')
        if t not in tasks or t in d or start.get('event')!='START' or end.get('event')!='END_ROW' or end.get('task')!=t:raise ValueError('matrix row')
        d[t]=end
    if set(d)!=tasks:raise ValueError('matrix tasks')
    return d

def audit():
    join=json.loads(JOIN.read_bytes());baseline=json.loads(BASELINE.read_bytes());bs={r['task_id']:r for r in baseline['rows']}
    if join.get('status')!='PASS_CPU_V5_DERIVED_COMPARISONS_ONLY' or set(join['tasks'])!=TASKS or set(bs)!=TASKS or len(baseline['rows'])!=24:raise ValueError('join/task family')
    selection=json.loads(SELECTION.read_bytes())
    if set(selection.get('all_rows',{}))!=TASKS or set(selection.get('failures',[]))!=N_Z or selection.get('original_events_sha256')!=sha((ORIG/'events.jsonl').read_bytes()):raise ValueError('preserved selection')
    orig=matrix(ORIG,TASKS,8);recovery=matrix(REC,N_Z,0);done={}
    for task in sorted(TASKS):
        is_nz=task in N_Z;first=orig[task];oe=events(ORIG/(task+'.jsonl'))
        if oe[0]!={'event':'START','task':task} or selection['all_rows'][task].get('journal_sha256')!=sha((ORIG/(task+'.jsonl')).read_bytes()):raise ValueError('original task or journal hash')
        if is_nz:
            if first.get('returncode')==0 or oe[-1].get('status')!='ERROR' or oe[-1].get('type')!='ModuleNotFoundError' or "release_gate" not in oe[-1].get('error',''):raise ValueError('expected original import failure')
            chosen=REC;selected=recovery[task];job='22623410'
        else:chosen=ORIG;selected=first;job='22621258'
        if selected.get('returncode')!=0 or selected.get('journal_complete') is not True:raise ValueError('selected row status')
        path=chosen/(task+'.jsonl');raw=path.read_bytes();records=[json.loads(x) for x in raw.splitlines()];entry=join['tasks'][task]
        if entry.get('job_id')!=job or Path(entry['journal']).name!=path.name or (WORKSPACE/entry['journal']).resolve()!=path.resolve() or entry.get('sha256')!=sha(raw):raise ValueError('join record')
        if records[0]!={'event':'START','task':task} or records[-1]!={'event':'END','status':'PASS_AUDIT_NOT_RELEASE'}:raise ValueError('selected row journal')
        comps=[r for r in records if r.get('event')=='COMPARISON'];built=[r for r in records if r.get('event')=='LEGACY_CONSTRUCTED']
        if len(comps)!=1 or len(built)!=1 or built[0].get('trainer_setup') is not False:raise ValueError('row records')
        result=comps[0]['result'];target=comps[0]['replacements']['_target']['after'];key='NZ' if is_nz else 'C'
        if result.get('status')!='MATCH_NOT_RELEASE' or result.get('paused_sha256')!=bs[task]['config_sha256'] or result.get('replacements')!=['_target','output_dir'] or target.get('factory_source_sha256')!=PROVIDERS[key] or target.get('execution_authority') is not False:raise ValueError('comparison identity')
        raw_base=(ROOT/'b1_b2_full_config_audit_20261107_v1/AUDIT_22617004'/(task+'.jsonl')).read_bytes()
        if sha(raw_base)!=bs[task]['journal_sha256']:raise ValueError('baseline journal')
        full=[x for x in map(json.loads,raw_base.splitlines()) if x.get('event')=='FULL_CONFIG' and x.get('status')=='PASS']
        if len(full)!=1 or full[0]['sha256']!=bs[task]['config_sha256']:raise ValueError('baseline config')
        reconstructed=copy.deepcopy(full[0]['canonical']);changes=comps[0]['replacements']
        if set(changes)!={'_target','output_dir'}:raise ValueError('replacement family')
        for field in reconstructed['fields']:
            if field[0] in changes:
                change=changes[field[0]]
                if field[1]!=change['before']:raise ValueError('replacement before')
                field[1]=change['after']
        encoded=json.dumps(reconstructed,sort_keys=True,separators=(',',':'),ensure_ascii=True,allow_nan=False).encode('ascii')
        if sha(encoded)!=result['active_sha256']:raise ValueError('active config reconstruction')
        done[task]={'job':job,'journal_sha256':sha(raw),'paused_sha256':result['paused_sha256'],'active_sha256':result['active_sha256'],'provider_sha256':target['factory_source_sha256']}
    return {'status':'VERIFIED_CPU_V5_DERIVED_ONLY_NOT_RELEASE','join_sha256':sha(JOIN.read_bytes()),'selection_sha256':sha(SELECTION.read_bytes()),'baseline_receipt_sha256':sha(BASELINE.read_bytes()),'original_events_sha256':sha((ORIG/'events.jsonl').read_bytes()),'recovery_events_sha256':sha((REC/'events.jsonl').read_bytes()),'tasks':done}
if __name__=='__main__':print(json.dumps(audit(),sort_keys=True,indent=2))
