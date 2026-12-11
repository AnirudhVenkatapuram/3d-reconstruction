"""Exploratory eligibility for transport, never an automatic paper decision."""
import math
import statistics

ARMS=('drop_zero','drop_zero_repeat','drop_only','attention_error_zero',
      'attention_error_drop','error_drop','shifted_attention_error_drop')
CONTROLS=tuple(a for a in ARMS if a!='attention_error_drop')


def screen(rows):
    values={}
    for r in rows:
        seed,arm=r['seed'],r['arm'];value=r['dreamsim']
        if seed not in [42,43,44] or arm not in ARMS or (seed,arm) in values or not math.isfinite(value):
            raise ValueError('Unexpected, duplicated or nonfinite endpoint')
        values[(seed,arm)]=value
    if set(values)!={(s,a) for s in [42,43,44] for a in ARMS}:
        raise ValueError('Need all21 endpoints before any transport decision')
    means={a:statistics.mean(values[(s,a)] for s in [42,43,44]) for a in ARMS}
    contrasts=[]
    for arm in CONTROLS:
        deltas=[values[(s,'attention_error_drop')]-values[(s,arm)] for s in [42,43,44]]
        contrasts.append(dict(control=arm,seed_deltas=deltas,seeds_improved=sum(d<0 for d in deltas),
            mean_delta=means['attention_error_drop']-means[arm]))
    return dict(eligible_for_locked_transport=all(c['mean_delta']<0 and c['seeds_improved']>=2 for c in contrasts),
        means=means,contrasts=contrasts,significance_claim=False,automatic_publication_decision=False,
        rule='Lower mean and at least2of3 seed improvements against every one of six controls; validation-selected screen')
