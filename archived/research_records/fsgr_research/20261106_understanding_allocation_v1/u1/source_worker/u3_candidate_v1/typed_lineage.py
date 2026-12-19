"""CPU reference for gsplat duplicate->split->remove slot correspondence.

Scoped to one common restored state and two children per split. Not gsplat code
and not a proof of valid GPU operation, state/RNG parity, or equal capacities.
"""
from dataclasses import dataclass
import math
import numpy as np
from typed_counts import Event

@dataclass(frozen=True)
class Item:
    slot: str
    parent: str
    role: str

def _mask(value,n,name):
    x=np.asarray(value)
    if x.shape!=(n,) or x.dtype!=np.bool_:raise ValueError(name+' must be aligned bool mask')
    return x

def post_growth(event,base_ids,clone_mask,split_mask):
    """Match gsplat order: duplicate appends, split keeps rest then child batches."""
    if not isinstance(event,Event):raise ValueError('typed event required')
    event.validate(); ids=list(base_ids);n=event.before
    if len(ids)!=n or any(not isinstance(x,str) or not x or ':' in x for x in ids) or len(set(ids))!=n:
        raise ValueError('unique nonempty unambiguous base lineage IDs required')
    clone=_mask(clone_mask,n,'clone'); split=_mask(split_mask,n,'split')
    if np.any(clone&split):raise ValueError('clone/split must be disjoint')
    if int(clone.sum())!=event.clones or int(split.sum())!=event.splits:raise ValueError('typed donor counts do not match')
    selected_clone=np.flatnonzero(clone).tolist();selected_split=np.flatnonzero(split).tolist()
    # Native duplicate appends copies in ascending index order. Native split
    # receives a zero-extended mask, keeps all unsplit originals plus clones,
    # then emits first child for all selected parents, followed by second child.
    items=[Item('base:'+ids[i],ids[i],'base') for i in range(n) if not split[i]]
    items += [Item('clone:'+str(slot),ids[i],'clone') for slot,i in enumerate(selected_clone)]
    items += [Item(f'split:{slot}:{child}',ids[i],f'split{child}') for child in (0,1) for slot,i in enumerate(selected_split)]
    if len(items)!=n+event.clones+event.splits or len({x.slot for x in items})!=len(items):raise RuntimeError('post-growth population/slots invalid')
    return items

def corresponding_prunes(event,branches,*,scores,forced):
    """Select shared abstract slots and map to each branch's *own* mask.

    Scores are exogenous and fixed before branching. Slots for surviving base IDs
    have same identity; clone/split slot ordinals denote corresponding operation
    slots, which may have different parent identities in different branches.
    """
    if not isinstance(event,Event):raise ValueError('typed event required')
    event.validate()
    if not isinstance(branches,dict) or len(branches)<2 or set(forced)!=set(branches):raise ValueError('branches and forced sets must agree')
    maps={}
    for name,items in branches.items():
        if len(items)!=event.before+event.clones+event.splits or any(not isinstance(x,Item) for x in items):raise ValueError('invalid post-growth branch')
        slotmap={x.slot:i for i,x in enumerate(items)}
        if len(slotmap)!=len(items):raise ValueError('duplicate slot')
        maps[name]=slotmap
    common=set.intersection(*(set(x) for x in maps.values()))
    required=set()
    for group in forced.values():
        if not isinstance(group,(set,frozenset)):raise ValueError('forced slots must be sets')
        required.update(group)
    if not required<=common:raise ValueError('forced removal lacks cross-branch correspondence')
    if not isinstance(scores,dict) or set(scores)!=common or any(not isinstance(v,(int,float)) or not math.isfinite(v) for v in scores.values()):
        raise ValueError('exogenous scores must cover exactly common slots')
    if len(required)>event.removals or len(common)<event.removals:raise ValueError('prune quota infeasible')
    ranked=sorted(common-required,key=lambda k:(-scores[k],k))
    selected=required|set(ranked[:event.removals-len(required)])
    masks={}
    for name,slotmap in maps.items():
        mask=np.zeros(len(slotmap),dtype=bool)
        for slot in selected:mask[slotmap[slot]]=True
        if int(mask.sum())!=event.removals or len(mask)-int(mask.sum())!=event.after:raise RuntimeError('post-prune count mismatch')
        masks[name]=mask
    return selected,masks

def persistent_lineages(event,items,remove_mask):
    """Propagate stable ancestry through this event, without slot-ID transfer."""
    if not isinstance(event,Event):raise ValueError('typed event required')
    event.validate()
    if len(items)!=event.before+event.clones+event.splits or any(not isinstance(x,Item) for x in items):raise ValueError('invalid post-growth branch')
    remove=_mask(remove_mask,len(items),'remove')
    if int(remove.sum())!=event.removals:raise ValueError('typed removal count mismatch')
    identities=[]
    for item,drop in zip(items,remove):
        if drop:continue
        if item.role=='base':new=item.parent
        elif item.role=='clone':new=f'{item.parent}/c@{event.step}'
        elif item.role in ('split0','split1'):new=f'{item.parent}/s{item.role[-1]}@{event.step}'
        else:raise ValueError('unknown lineage role')
        identities.append(new)
    if len(identities)!=event.after or len(set(identities))!=len(identities):raise ValueError('lineage collision or incorrect population')
    return identities
