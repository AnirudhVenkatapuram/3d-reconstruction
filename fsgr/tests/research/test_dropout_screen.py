import pytest
from fsgr.research.dropout_screen import ARMS,screen


def rows():
    return [dict(seed=s,arm=a,dreamsim=.2 if a=='attention_error_drop' else .3) for s in [42,43,44] for a in ARMS]


def test_clear_gain_qualifies_for_transport_without_publication_claim():
    r=screen(rows())
    assert r['eligible_for_locked_transport'] and not r['automatic_publication_decision'] and not r['significance_claim']


def test_mean_gain_does_not_hide_two_seed_regressions():
    r=rows()
    for x in r:
        if x['arm']=='attention_error_drop':x['dreamsim']=.01 if x['seed']==42 else .31
    assert not screen(r)['eligible_for_locked_transport']


def test_both_zero_controls_must_be_beaten():
    r=rows()
    for x in r:
        if x['arm']=='drop_zero_repeat':x['dreamsim']=.19
    assert not screen(r)['eligible_for_locked_transport']


def test_tie_is_not_an_improvement():
    r=rows()
    for x in r:
        if x['arm']=='error_drop':x['dreamsim']=.2
    assert not screen(r)['eligible_for_locked_transport']


@pytest.mark.parametrize('kind',['missing','duplicate','nan'])
def test_incomplete_or_invalid_endpoints_cannot_trigger_a_branch(kind):
    r=rows()
    if kind=='missing':r.pop()
    elif kind=='duplicate':r.append(r[0].copy())
    else:r[0]['dreamsim']=float('nan')
    with pytest.raises(ValueError):screen(r)
