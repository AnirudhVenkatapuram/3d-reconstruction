"""Finite correctness schedule and actual strategy-call witness; not released."""
from dataclasses import dataclass
from contextlib import contextmanager

class ScheduleRefused(RuntimeError):pass

@dataclass(frozen=True)
class FrozenSchedule:
    start_step:int
    end_step:int
    event_step:int
    def __post_init__(self):
        if any(type(x) is not int for x in (self.start_step,self.end_step,self.event_step)):
            raise ScheduleRefused('integer bounds required')
        if self.start_step!=1001 or self.event_step!=1100 or self.end_step!=1100:
            raise ScheduleRefused('candidate supports only restored 1001 through prescribed 1100')

def eligible(strategy,step):
    names=('refine_start_iter','refine_stop_iter','refine_every','reset_every','pause_refine_after_reset')
    vals=[getattr(strategy,k,None) for k in names]
    if any(type(x) is not int for x in vals):raise ScheduleRefused('strategy schedule unavailable')
    start,stop,every,reset,pause=vals
    if every<=0 or reset<=0 or pause<0:raise ScheduleRefused('invalid refinement schedule')
    if not (step>start and step<stop and step%every==0 and step%reset>=pause):raise ScheduleRefused('prescribed event is not eligible in actual strategy')

@contextmanager
def witness_growth(strategy,step,before_growth=None):
    """Observe entry to actual _grow_gs; not proof that any parent was selected."""
    eligible(strategy,step)
    original=strategy._grow_gs
    had_own='_grow_gs' in strategy.__dict__;old=strategy.__dict__.get('_grow_gs')
    seen=[]
    def wrapped(*args,**kwargs):
        actual_step=kwargs.get('step',args[3] if len(args)==4 else None)
        if actual_step!=step:raise ScheduleRefused('growth call at unexpected step')
        if seen:raise ScheduleRefused('duplicate growth calls')
        if before_growth is not None:before_growth()
        result=original(*args,**kwargs)
        seen.append(result)
        return result
    strategy._grow_gs=wrapped
    try:
        yield seen
        if not seen:raise ScheduleRefused('prescribed growth callback not observed')
    finally:
        if had_own:strategy._grow_gs=old
        else:del strategy._grow_gs
