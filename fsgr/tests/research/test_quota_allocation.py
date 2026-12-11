import pytest
import torch
from fsgr.research.quota_allocation import growth_masks


@pytest.mark.parametrize("strength", [0., .25, .5])
def test_uniform_matches_native_with_forced_small_overlap(strength):
    g = torch.tensor([.2, .5, .7, 1., .3])
    small = torch.tensor([True, True, True, False, False])
    forced = torch.tensor([False, True, False, False, True])
    a, b, audit = growth_masks(g, small, forced, torch.full_like(g, .5), threshold=.4, strength=strength)
    assert torch.equal(a, (g > .4) & small)
    assert torch.equal(b, ((g > .4) & ~small) | forced)
    assert a[1] and b[1]  # Preserve native overlap, rather than silently fixing it.
    assert audit["changed_duplicate"] == audit["changed_split"] == 0


def test_attention_changes_locations_without_extra_growth():
    g = torch.tensor([.6, .5, .39, .38, .1, .2])
    small = torch.tensor([True, True, True, False, False, False])
    forced = torch.tensor([False, False, False, False, True, False])
    a, b, audit = growth_masks(g, small, forced, torch.tensor([0., 0., 1., 1., 0., 0.]), threshold=.4, strength=.5)
    assert a.sum() == 2 and a[2] and b.sum() == 1 and b[4]
    assert audit["changed_duplicate"] > 0


@pytest.mark.parametrize("seed", range(6))
def test_counts_and_mandatory_splits_preserved_for_arbitrary_states(seed):
    gen = torch.Generator().manual_seed(seed)
    g = torch.rand(111, generator=gen)
    small = torch.rand(111, generator=gen) > .5
    forced = torch.rand(111, generator=gen) > .8
    sal = torch.rand(111, generator=gen)
    before = [v.clone() for v in [g, small, forced, sal]]
    rng = gen.get_state().clone()
    a, b, audit = growth_masks(g, small, forced, sal, threshold=.6, strength=.5)
    assert int(a.sum()) == int(((g > .6) & small).sum())
    assert int(b.sum()) == int((((g > .6) & ~small) | forced).sum())
    assert b[forced].all() and not a[~small].any()
    assert all(torch.equal(x, y) for x, y in zip(before, [g, small, forced, sal]))
    assert torch.equal(gen.get_state(), rng)


def test_zero_strength_preserves_nonuniform_guide_and_threshold_ties():
    g = torch.tensor([.4, .5, .6, .6])
    small = torch.tensor([True, True, True, False])
    forced = torch.zeros(4, dtype=torch.bool)
    a, b, _ = growth_masks(g, small, forced, torch.tensor([0., 1., .5, 0.]), threshold=.5, strength=0)
    assert torch.equal(a, torch.tensor([False, False, True, False]))
    assert torch.equal(b, torch.tensor([False, False, False, True]))


@pytest.mark.parametrize("strength", [-.1, 1., float('nan')])
def test_invalid_strength_rejected(strength):
    with pytest.raises(ValueError):
        growth_masks(torch.ones(2), torch.ones(2, dtype=torch.bool), torch.zeros(2, dtype=torch.bool),
                     torch.ones(2), threshold=.1, strength=strength)


def test_nan_priority_is_rejected():
    with pytest.raises(ValueError):
        growth_masks(torch.ones(2), torch.ones(2, dtype=torch.bool), torch.zeros(2, dtype=torch.bool),
                     torch.tensor([.5, float('nan')]), threshold=.1, strength=.25)
