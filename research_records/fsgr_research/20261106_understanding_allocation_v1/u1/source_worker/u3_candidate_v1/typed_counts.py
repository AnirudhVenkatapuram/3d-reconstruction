"""CPU reference for exogenous typed counts; not integrated into a trainer."""
from dataclasses import dataclass
import numpy as np

@dataclass(frozen=True)
class Event:
    step: int
    before: int
    clones: int
    splits: int
    removals: int
    after: int
    def validate(self):
        values = (self.step, self.before, self.clones, self.splits, self.removals, self.after)
        if any(type(v) is not int or v < 0 for v in values):
            raise ValueError('event fields must be nonnegative integers')
        if self.after != self.before + self.clones + self.splits - self.removals:
            raise ValueError('inconsistent typed event population')
        if self.clones + self.splits > self.before or self.removals > self.before + self.clones + self.splits:
            raise ValueError('impossible operation counts')

def validate_schedule(events):
    if not events: raise ValueError('empty schedule')
    for i, event in enumerate(events):
        event.validate()
        if i and (event.step <= events[i-1].step or event.before != events[i-1].after):
            raise ValueError('event schedule discontinuity')

def select(keys, scores, eligible, forced, count):
    """Highest score first, ties by immutable lineage key; include forced IDs."""
    keys = list(keys); n = len(keys)
    if not all(isinstance(x, str) and x for x in keys) or len(set(keys)) != n:
        raise ValueError('lineage keys must be unique nonempty strings')
    scores = np.asarray(scores, dtype=np.float64)
    eligible = np.asarray(eligible); forced = np.asarray(forced)
    if scores.shape != (n,) or not np.isfinite(scores).all(): raise ValueError('invalid rankings')
    if eligible.shape != (n,) or forced.shape != (n,) or eligible.dtype != np.bool_ or forced.dtype != np.bool_:
        raise ValueError('masks must be aligned boolean arrays')
    if type(count) is not int or count < 0 or np.any(forced & ~eligible): raise ValueError('invalid quota or forced set')
    if int(forced.sum()) > count or int(eligible.sum()) < count: raise ValueError('quota cannot be legally satisfied')
    selected = forced.copy()
    candidates = [i for i in range(n) if eligible[i] and not forced[i]]
    candidates.sort(key=lambda i: (-scores[i], keys[i]))
    selected[candidates[:count-int(forced.sum())]] = True
    if int(selected.sum()) != count: raise RuntimeError('internal selection error')
    return selected

def select_growth(event, keys, clone_scores, split_scores, clone_eligible, split_eligible, forced_splits):
    event.validate()
    if len(keys) != event.before: raise ValueError('population does not match frozen event')
    clone_eligible = np.asarray(clone_eligible); split_eligible = np.asarray(split_eligible)
    if clone_eligible.dtype != np.bool_ or split_eligible.dtype != np.bool_ or clone_eligible.shape != (event.before,) or split_eligible.shape != (event.before,):
        raise ValueError('invalid typed eligibility')
    if np.any(clone_eligible & split_eligible): raise ValueError('clone and split eligible universes must be disjoint')
    clone = select(keys, clone_scores, clone_eligible, np.zeros(event.before, dtype=np.bool_), event.clones)
    split = select(keys, split_scores, split_eligible, forced_splits, event.splits)
    return clone, split

def select_removals(event, post_growth_keys, scores, eligible, forced):
    event.validate()
    if len(post_growth_keys) != event.before + event.clones + event.splits:
        raise ValueError('post-growth population does not match frozen event')
    return select(post_growth_keys, scores, eligible, forced, event.removals)
