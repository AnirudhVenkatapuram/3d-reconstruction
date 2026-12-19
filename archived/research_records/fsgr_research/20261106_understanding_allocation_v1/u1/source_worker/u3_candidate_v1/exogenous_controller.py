"""CPU reference QA/QT paired typed-count controller, not a trainer.

Common eligible parents use exact globally stable lineage IDs, never matching
unrelated array positions. Invalid/unavailable correspondence aborts the event.
"""
import hashlib,json,math
from pathlib import Path
import numpy as np
from typed_counts import Event,select,validate_schedule
from typed_lineage import post_growth,corresponding_prunes

def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def load_schedule(path,expected_sha,*,expected_donor_task):
    if sha(path)!=expected_sha:raise RuntimeError('exogenous event tape changed')
    raw=json.loads(Path(path).read_text())
    if not isinstance(raw,dict) or set(raw)!={'donor_task','events'} or not isinstance(raw['donor_task'],str) or not raw['donor_task']:
        raise ValueError('invalid exogenous schedule provenance')
    if not isinstance(expected_donor_task,str) or not expected_donor_task or raw['donor_task']!=expected_donor_task:raise ValueError('wrong prescribed native donor')
    events=[]
    for item in raw['events']:
        if not isinstance(item,dict) or set(item)!={'step','before','clones','splits','removals','after'}:raise ValueError('invalid typed event')
        events.append(Event(**item))
    validate_schedule(events)
    return raw['donor_task'],events

def _field(field,n):
    if not isinstance(field,dict) or set(field)!={'ids','clone_eligible','split_eligible','forced_split','scores'}:raise ValueError('invalid field schema')
    ids=list(field['ids'])
    if len(ids)!=n or len(set(ids))!=n or any(not isinstance(x,str) or not x or ':' in x for x in ids):raise ValueError('invalid lineage IDs')
    masks={}
    for name in ('clone_eligible','split_eligible','forced_split'):
        a=np.asarray(field[name])
        if a.shape!=(n,) or a.dtype!=np.bool_:raise ValueError('invalid eligibility mask')
        masks[name]=a
    if np.any(masks['clone_eligible']&masks['split_eligible']) or np.any(masks['forced_split']&~masks['split_eligible']):raise ValueError('overlap or illegal mandatory split')
    scores=np.asarray(field['scores'],dtype=float)
    if scores.shape!=(n,) or not np.isfinite(scores).all():raise ValueError('invalid ranking scores')
    return ids,masks,scores

def select_paired(event,qa,qt):
    if not isinstance(event,Event):raise ValueError('exogenous typed event required')
    event.validate();parsed={name:_field(field,event.before) for name,field in [('QA',qa),('QT',qt)]}
    sets={}
    for name,(ids,m,_) in parsed.items():
        sets[name]={kind:{ids[i] for i in np.flatnonzero(m[kind])} for kind in m}
    clone_common=sets['QA']['clone_eligible']&sets['QT']['clone_eligible']
    split_common=sets['QA']['split_eligible']&sets['QT']['split_eligible']
    forced=sets['QA']['forced_split']|sets['QT']['forced_split']
    if clone_common&split_common or not forced<=split_common:raise ValueError('mandatory or typed pool not common')
    if len(clone_common)<event.clones or len(split_common)<event.splits or len(forced)>event.splits:
        raise ValueError('common eligible universe cannot honor exogenous quota')
    result={}
    for name,(ids,_,score) in parsed.items():
        ce=np.array([x in clone_common for x in ids],dtype=bool)
        se=np.array([x in split_common for x in ids],dtype=bool)
        fs=np.array([x in forced for x in ids],dtype=bool)
        cm=select(ids,score,ce,np.zeros(event.before,dtype=bool),event.clones)
        sm=select(ids,score,se,fs,event.splits)
        result[name]={'clone':cm,'split':sm,'post_growth':post_growth(event,ids,cm,sm)}
    return result

def prune_paired(event,selected_branches,*,exogenous_slot_scores,forced_slots):
    if set(selected_branches)!={'QA','QT'}:raise ValueError('paired branches required')
    branches={k:v['post_growth'] for k,v in selected_branches.items()}
    selected,masks=corresponding_prunes(event,branches,scores=exogenous_slot_scores,forced=forced_slots)
    return {'selected_slots':selected,'masks':masks,'label':'diagnostic operation-slot correspondence; not equal capacity'}
