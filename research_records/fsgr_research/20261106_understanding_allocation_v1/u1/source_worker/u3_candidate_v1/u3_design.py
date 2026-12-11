"""U3 design/reference controls. No trainer, launch, GPU or job submission."""
import hashlib,json,re
from pathlib import Path
import numpy as np
from typed_counts import Event,select_growth

CASES=((c,s) for c in ('t02','t04') for s in (42,43))
ARMS=('gradient','gradient_repeat','aligned','shifted','uniform')
_HEX=re.compile(r'^[0-9a-f]{64}$')

def replay_rows():
    return [dict(task_id=f'U3a-{cap}-s{seed}-{donor}-{feat}-r{rep}',capture=cap,seed=seed,donor=donor,
                 donor_task=f'U2-{cap}-s{seed}-r0-{donor}',feature=feat,repeat=rep,
                 map_reinjection=False,oracle_diagnostic=True)
            for cap in ('t02','t04') for seed in (42,43) for donor in ('Z','A') for feat in ('off','on') for rep in (0,1)]

def actual_events(steps):
    if not isinstance(steps,list) or any(type(v) is not int or v<0 for v in steps) or steps!=sorted(set(steps)):
        raise ValueError('event list must be sorted unique nonnegative steps')
    result=[]
    for requested in (3000,10000):
        matches=[x for x in steps if x>=requested]
        if not matches:raise ValueError('missing requested or later event')
        result.append(matches[0])
    if result[0]==result[1]:raise ValueError('event states must differ')
    return result

def fork_rows(events):
    if not isinstance(events,dict) or set(events)!={'t02','t04'}:raise ValueError('event schedules required for both captures')
    positions={cap:actual_events(events[cap]) for cap in events}
    return [dict(task_id=f'U3b-{cap}-s{seed}-e{event}-{arm}',capture=cap,seed=seed,event_step=event,
                 arm=arm,native_donor=f'U2-{cap}-s{seed}-r0-N',post_steps=500)
            for cap in ('t02','t04') for seed in (42,43) for event in positions[cap] for arm in ARMS]

def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''):h.update(chunk)
    return h.hexdigest()

def validate_donor_tape(directory,*,expected_manifest_sha):
    """Read-only exact history tape identity/count/hash audit; not GPU replay."""
    root=Path(directory).resolve(strict=True);path=root/'manifest.json'
    if not _HEX.fullmatch(expected_manifest_sha) or sha(path)!=expected_manifest_sha:raise RuntimeError('donor tape manifest changed')
    manifest=json.loads(path.read_text())
    if manifest.get('mode')!='adaptive_record' or manifest.get('exact_event_count_rng_checks') is not True:raise RuntimeError('not a recorded exact-history tape')
    phases=manifest.get('phases')
    if not isinstance(phases,list) or not phases:raise RuntimeError('empty tape')
    count=0;last_step=-1;last_after=None
    for phase in phases:
        step=phase.get('step'); before=phase.get('before'); after=phase.get('after')
        if type(step) is not int or step<last_step or phase.get('phase') not in ('grow','prune') or type(before) is not int or before<0 or type(after) is not int or after<0:
            raise RuntimeError('invalid phase')
        if last_after is not None and before!=last_after:raise RuntimeError('discontinuous tape population')
        last_step=step;current=before
        for event in phase['operations']:
            op=event.get('operation');selected=event.get('selected');length=event.get('mask_length')
            if op not in ('duplicate','split','remove') or event.get('before')!=current or type(selected) is not int or selected<0 or length!=current:
                raise RuntimeError('invalid tape operation')
            for key in ('rng_before','rng_after'):
                r=event.get(key)
                if not isinstance(r,dict) or not {'python','numpy','torch_cpu','torch_cuda'}<=set(r) or any(not isinstance(v,str) or not _HEX.fullmatch(v) for v in r.values()):raise RuntimeError('invalid RNG signature')
            name=event.get('mask_file')
            if not isinstance(name,str):raise RuntimeError('missing mask filename')
            p=(root/name).resolve()
            if not p.is_relative_to(root) or not _HEX.fullmatch(event.get('mask_sha256','')) or sha(p)!=event['mask_sha256']:raise RuntimeError('mask path/hash mismatch')
            packed=np.load(p,allow_pickle=False)
            if packed.dtype!=np.uint8 or packed.ndim!=1 or packed.size!=(length+7)//8:raise RuntimeError('invalid packed mask')
            bits=np.unpackbits(packed)
            if int(bits[:length].sum())!=selected or int(bits[length:].sum())!=0:raise RuntimeError('invalid selected count or padding')
            predicted=current+(selected if op in ('duplicate','split') else -selected)
            if predicted<0 or event.get('after')!=predicted:raise RuntimeError('invalid typed operation population')
            current=predicted;count+=1
        if current!=after:raise RuntimeError('phase population mismatch')
        last_after=after
    if count!=manifest.get('total_operations'):raise RuntimeError('missing topology operations')
    return dict(manifest_sha256=expected_manifest_sha,phases=len(phases),operations=count,mode='oracle_history',gpu_replay_verified=False)

def choose_local_branches(event,keys,clone_eligible,split_eligible,forced_splits,scores,*,random_seed):
    """Create all five parent-choice masks from one state, with exact counts."""
    if not isinstance(event,Event) or not isinstance(scores,dict) or set(scores)!={'gradient','aligned','shifted'}:raise ValueError('missing frozen event or rankings')
    if type(random_seed) is not int or random_seed<0:raise ValueError('explicit nonnegative random seed required')
    ce=np.asarray(clone_eligible);se=np.asarray(split_eligible)
    if int(ce.sum())<=event.clones and int(se.sum())<=event.splits:raise ValueError('no genuinely selectable candidate pool')
    random=np.random.default_rng(random_seed).random(event.before)
    rankings={'gradient':scores['gradient'],'gradient_repeat':scores['gradient'],'aligned':scores['aligned'],'shifted':scores['shifted'],'uniform':random}
    out={}
    for arm in ARMS:
        clone,split=select_growth(event,keys,rankings[arm],rankings[arm],ce,se,forced_splits)
        out[arm]={'clone':clone,'split':split}
    if not np.array_equal(out['gradient']['clone'],out['gradient_repeat']['clone']) or not np.array_equal(out['gradient']['split'],out['gradient_repeat']['split']):raise RuntimeError('repeat selection mismatch')
    return out

def launch(*args,**kwargs):raise RuntimeError('U3 is NOT_RELEASED; no training or job submission')
