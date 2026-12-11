"""Candidate actual gsplat typed-event intervention for one restored U3b fork.

Not an executable worker: no U3 correctness release, real event state, 500-step
continuation, scoring or scheduler integration exists. The caller must validate
the frozen task/source/state and collect results; never reuse masks across fields.
"""
import hashlib,sys
from pathlib import Path
import numpy as np
import torch
from u3_worker import CONTROLS,REPLAY,CONTROL_PINS,REPLAY_PIN,Refused,sha,verify_sources
OPS_SHA='dd2d9b1c8ba5993115d23cc8d5e43153d03c4dcb5979297e2015eaae81b4828b'
DEFAULT_SHA='21e28f5c3782765a73388e5867078c0fc4f02f7f8eafd87c714f4535df8d8c63'
LINEAGE_SHA='b1829b5069225695ea9046a392d546ecd42ef649574540449760577e5361dba2'

# No bypass on the public path: a future master-frozen child specification and
# correctness release must replace this stop in a new reviewed source version.
def _require_released():
    raise Refused('U3 fork is NOT_RELEASED; no frozen correctness spec exists')

def _native_mandatory_prune(strategy,params,state,step):
    result=torch.sigmoid(params['opacities'].flatten()) < strategy.prune_opa
    if step>strategy.reset_every:
        result=result | (torch.exp(params['scales']).max(dim=-1).values>strategy.prune_scale3d*state['scene_scale'])
        if step<strategy.refine_scale2d_stop_iter:
            result=result | (state['radii']>strategy.prune_scale2d)
    return result

@torch.no_grad()
def _apply_verified_event(model,optimizers,*,event,base_ids,clone_mask,split_mask,prune_slots,expected_rng_before):
    """Apply a frozen local event; failure after first mutation invalidates task.

    `prune_slots` must have been selected over the common branch-slot
    intersection before held-out outcomes. Real native prune eligibility is
    checked *after* growth and must be a subset of selected slots. Caller must
    restore the exact common pre-event state and ensure split RNG parity.
    """
    controls,replay=verify_sources()
    from typed_counts import Event
    # typed_lineage is separately source-pinned below before import.
    lineage_path=CONTROLS/'typed_lineage.py'
    if sha(lineage_path)!=LINEAGE_SHA:raise Refused('lineage source identity mismatch')
    if str(CONTROLS) not in sys.path:sys.path.insert(0,str(CONTROLS))
    from typed_lineage import post_growth,persistent_lineages
    import gsplat.strategy.ops as ops
    import gsplat.strategy.default as default
    if sha(ops.__file__)!=OPS_SHA or sha(default.__file__)!=DEFAULT_SHA:raise Refused('gsplat backend source changed')
    if type(model.strategy) is not default.DefaultStrategy:raise Refused('native DefaultStrategy required')
    if not isinstance(event,Event):raise Refused('frozen typed event required')
    event.validate();params=model.gauss_params;state=model.strategy_state
    if model.step!=event.step or len(params['means'])!=event.before:raise Refused('wrong restored event state')
    clone=np.asarray(clone_mask);split=np.asarray(split_mask)
    items=post_growth(event,base_ids,clone,split)  # validates typed quotas/disjointness
    if event.before+event.clones+event.splits>5_000_000:raise Refused('RESOURCE_ABORT: projected population exceeds 5M')
    slots=[x.slot for x in items]
    if not isinstance(prune_slots,(set,frozenset)) or len(prune_slots)!=event.removals or not prune_slots<=set(slots):
        raise Refused('frozen prune slots unavailable or wrong count')
    # The replay module hashes Python/NumPy/torch CPU + CUDA RNG together.
    tape_module=sys.modules.get('guarded_topology_replay')
    if tape_module is None or Path(tape_module.__file__).resolve()!=(REPLAY/'guarded_topology_replay.py').resolve():raise Refused('pinned RNG source missing')
    rng_before=tape_module.rng_signature()
    if rng_before!=expected_rng_before:raise Refused('split RNG initial state differs')
    device=params['means'].device
    cm=torch.as_tensor(clone,dtype=torch.bool,device=device)
    sm=torch.as_tensor(split,dtype=torch.bool,device=device)
    if int(cm.sum()):ops.duplicate(params=params,optimizers=optimizers,state=state,mask=cm)
    split_extended=torch.cat((sm,torch.zeros(event.clones,dtype=torch.bool,device=device)))
    if int(split_extended.sum()):ops.split(params=params,optimizers=optimizers,state=state,mask=split_extended,revised_opacity=model.strategy.revised_opacity)
    if len(params['means'])!=len(items):raise Refused('actual post-growth population mismatch; discard task')
    removal=torch.tensor([slot in prune_slots for slot in slots],dtype=torch.bool,device=device)
    mandatory=_native_mandatory_prune(model.strategy,params,state,event.step)
    if mandatory.shape!=removal.shape or bool(torch.any(mandatory & ~removal)):
        raise Refused('native required pruning not contained in frozen slots; discard task')
    if int(removal.sum()):ops.remove(params=params,optimizers=optimizers,state=state,mask=removal)
    if len(params['means'])!=event.after:raise Refused('actual post-prune population mismatch; discard task')
    return {'status':'EVENT_APPLIED_NOT_AUDITED','step':event.step,'clone_count':event.clones,'split_count':event.splits,'removal_count':event.removals,'after':event.after,'persistent_lineages':persistent_lineages(event,items,removal.cpu().numpy()),'rng_before':rng_before,'rng_after':tape_module.rng_signature(),'quality_result':False}

def apply_event(*args,**kwargs):
    _require_released()
    return _apply_verified_event(*args,**kwargs)

@torch.no_grad()
def _prepare_common_prunes(model,optimizers,*,event,base_ids,clone_eligible,split_eligible,forced_splits,scores,random_seed,prune_seed):
    """Derive fixed common removal slots from five same-state dry operations.

    No renderer or held-out images are used. Branches run on temporary copied
    parameters/optimizer/strategy state under the same split RNG; no original
    state is deliberately mutated. A caller must independently prove exact
    pre-event restoration and selected score provenance before scientific use.
    """
    import copy,random
    controls,_=verify_sources()
    from typed_counts import Event
    from typed_lineage import post_growth,corresponding_prunes
    import gsplat.strategy.ops as ops
    import gsplat.strategy.default as default
    if sha(ops.__file__)!=OPS_SHA or sha(default.__file__)!=DEFAULT_SHA or type(model.strategy) is not default.DefaultStrategy:
        raise Refused('native gsplat strategy/source required')
    if not isinstance(event,Event) or model.step!=event.step or len(model.gauss_params['means'])!=event.before:raise Refused('wrong event state')
    if type(prune_seed) is not int or prune_seed<0:raise Refused('frozen nonnegative prune seed required')
    event.validate()
    if event.before+event.clones+event.splits>5_000_000:raise Refused('RESOURCE_ABORT: projected population exceeds 5M')
    branches=controls.choose_local_branches(event,base_ids,clone_eligible,split_eligible,forced_splits,scores,random_seed=random_seed)
    itemsets={arm:post_growth(event,base_ids,x['clone'],x['split']) for arm,x in branches.items()}
    before_cpu=torch.get_rng_state().clone();before_cuda=torch.cuda.get_rng_state_all() if torch.cuda.is_initialized() else None
    before_py=random.getstate();before_np=np.random.get_state()
    forced={};post_rng={};device=model.gauss_params['means'].device
    try:
        for arm,masks in branches.items():
            torch.set_rng_state(before_cpu)
            if before_cuda is not None:torch.cuda.set_rng_state_all(before_cuda)
            params,opts,state=copy.deepcopy((model.gauss_params,optimizers,model.strategy_state))
            for name,p in params.items():
                if name not in opts or not any(q is p for g in opts[name].param_groups for q in g['params']):
                    raise Refused('copied optimizer parameter binding differs')
            cm=torch.as_tensor(masks['clone'],dtype=torch.bool,device=device)
            sm=torch.as_tensor(masks['split'],dtype=torch.bool,device=device)
            if int(cm.sum()):ops.duplicate(params=params,optimizers=opts,state=state,mask=cm)
            sm=torch.cat((sm,torch.zeros(event.clones,dtype=torch.bool,device=device)))
            if int(sm.sum()):ops.split(params=params,optimizers=opts,state=state,mask=sm,revised_opacity=model.strategy.revised_opacity)
            mandatory=_native_mandatory_prune(model.strategy,params,state,event.step)
            if mandatory.ndim!=1 or len(mandatory)!=len(itemsets[arm]):raise Refused('mandatory prune shape mismatch')
            forced[arm]={item.slot for item,yes in zip(itemsets[arm],mandatory.cpu().tolist()) if yes}
            post_rng[arm]={'cpu':hashlib.sha256(torch.get_rng_state().numpy().tobytes()).hexdigest(),
                'cuda':[hashlib.sha256(x.cpu().numpy().tobytes()).hexdigest() for x in torch.cuda.get_rng_state_all()] if before_cuda is not None else []}
            del params,opts,state
        common=set.intersection(*({item.slot for item in values} for values in itemsets.values()))
        # Fixed pseudorandom rankings depend only on slot and frozen seed, not quality.
        ranking={slot:int.from_bytes(hashlib.sha256(f'U3-prune-v1:{prune_seed}:{slot}'.encode()).digest(),'big') for slot in common}
        selected,removals=corresponding_prunes(event,itemsets,scores=ranking,forced=forced)
        if len({str(v) for v in post_rng.values()})!=1:raise Refused('branch split RNG streams differ')
        return {'selection':branches,'prune_slots':selected,'removal_masks':removals,'forced_slots':forced,'post_split_rng':post_rng,'quality_result':False,'slot_policy':'corresponding operation-slot ordinals; parents can differ'}
    finally:
        torch.set_rng_state(before_cpu)
        if before_cuda is not None:torch.cuda.set_rng_state_all(before_cuda)
        random.setstate(before_py);np.random.set_state(before_np)


def _continue_500(trainer,event_step,*,original_iteration,before_location,after_location,deadline,monotonic):
    """Run exactly 500 optimizer steps after an event; topology stays fixed.

    Native growth/prune callbacks are replaced with zero-operation callbacks,
    so the native scheduled statistic resets still happen. All direct gsplat
    duplicate/split/remove aliases fail closed. Opacity reset in this window is
    rejected rather than hidden. Initial event handling and restoration must
    have completed before calling this function. Exceptions invalidate task.
    """
    import types
    import gsplat.strategy.ops as ops
    import gsplat.strategy.default as default
    if type(event_step) is not int or event_step not in (3200,3400,10000):raise Refused('event timing not the source-derived candidate schedule')
    if sha(ops.__file__)!=OPS_SHA or sha(default.__file__)!=DEFAULT_SHA:raise Refused('gsplat source mismatch')
    model=trainer.pipeline.model;strategy=model.strategy
    if type(strategy) is not default.DefaultStrategy or model.step!=event_step:raise Refused('wrong native strategy or event state')
    if any(s % strategy.reset_every == 0 for s in range(event_step+1,event_step+501)):
        raise Refused('opacity reset in 500-step window is not specified')
    if not callable(original_iteration) or not callable(monotonic):raise Refused('iteration/deadline required')
    n=len(model.gauss_params['means']);params={k:id(v) for k,v in model.gauss_params.items()}
    if n>5_000_000:raise Refused('RESOURCE_ABORT: initial population exceeds 5M')
    old_methods={name:(name in vars(strategy),vars(strategy).get(name)) for name in ('_grow_gs','_prune_gs')}
    originals={}
    for name in ('duplicate','split','remove'):
        a=getattr(ops,name);b=getattr(default,name)
        if a is not b:raise Refused('unexpected topology alias before lock')
        originals[name]=(a,b)
    def no_growth(_self,*args,**kwargs):return (0,0)
    def no_prune(_self,*args,**kwargs):return 0
    def forbidden(*args,**kwargs):raise Refused('topology operation attempted during fixed 500 steps')
    strategy._grow_gs=types.MethodType(no_growth,strategy);strategy._prune_gs=types.MethodType(no_prune,strategy)
    for name in originals:setattr(ops,name,forbidden);setattr(default,name,forbidden)
    try:
        for step in range(event_step+1,event_step+501):
            if monotonic()>=deadline:raise TimeoutError('U3 short fork time exhausted')
            trainer.step=step;trainer.pipeline.train()
            for callback in trainer.callbacks:callback.run_callback_at_location(step,location=before_location)
            if model.step!=step:raise Refused('model step callback did not run')
            loss,loss_dict,metrics=original_iteration(trainer,step)
            if not isinstance(loss,torch.Tensor) or loss.numel()!=1 or not bool(torch.isfinite(loss).all()) or not isinstance(loss_dict,dict) or not isinstance(metrics,dict):
                raise Refused('invalid optimizer iteration result')
            for callback in trainer.callbacks:callback.run_callback_at_location(step,location=after_location)
            if len(model.gauss_params['means'])!=n or {k:id(v) for k,v in model.gauss_params.items()}!=params:
                raise Refused('population or parameter identities changed during topology lock')
        return {'status':'CONTINUED_NOT_AUDITED','optimizer_steps':500,'start_step':event_step+1,'end_step':event_step+500,'population':n,'quality_result':False}
    finally:
        for name,(a,b) in originals.items():setattr(ops,name,a);setattr(default,name,b)
        for name,(had,value) in old_methods.items():
            if had:setattr(strategy,name,value)
            elif name in vars(strategy):delattr(strategy,name)


def continue_500(*args,**kwargs):
    _require_released()
    return _continue_500(*args,**kwargs)
