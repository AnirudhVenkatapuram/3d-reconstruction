import pytest
import torch

from fsgr.research.gaussian_dropout import mask_opacities, scheduled_probability


@pytest.mark.parametrize("training,probability", [(True, 0.), (False, .1)])
def test_bypass_preserves_tensor_graph_and_rng(training, probability):
    x = torch.rand(20, requires_grad=True)
    state = torch.get_rng_state().clone()
    y, mask = mask_opacities(x, probability=probability, seed=42, step=2000, training=training)
    assert y is x and mask is None and torch.equal(state, torch.get_rng_state())


def test_mask_is_reproducible_independent_of_global_rng_and_step_addressed():
    x = torch.ones(20000)
    state = torch.get_rng_state().clone()
    a, m = mask_opacities(x, probability=.1, seed=42, step=2000, training=True)
    assert torch.equal(state, torch.get_rng_state())
    torch.rand(37)
    b, n = mask_opacities(x, probability=.1, seed=42, step=2000, training=True)
    _, other = mask_opacities(x, probability=.1, seed=42, step=2001, training=True)
    assert torch.equal(a, b) and torch.equal(m, n) and not torch.equal(m, other)
    assert .085 < float((~m).float().mean()) < .115


def test_gradient_and_index_alignment_without_opacity_inflation():
    x = torch.linspace(.001, .999, 1000, requires_grad=True)
    before = x.detach().clone()
    y, keep = mask_opacities(x, probability=.1, seed=44, step=3000, training=True)
    y.sum().backward()
    assert y.shape == x.shape and torch.equal(x.detach(), before)
    assert torch.equal(y[keep], x[keep]) and torch.count_nonzero(y[~keep]) == 0
    assert torch.equal(x.grad, keep.float()) and y.max() <= x.max()


def test_schedule_reaches_declared_constant_and_has_exact_warmup():
    assert [scheduled_probability(t) for t in [0, 1000, 1500, 2000, 29999]] == [0, 0, .05, .1, .1]


@pytest.mark.parametrize("bad", [-.1, 1., float('nan')])
def test_invalid_probabilities_rejected(bad):
    with pytest.raises(ValueError):
        scheduled_probability(1001, maximum=bad)
    with pytest.raises(ValueError):
        mask_opacities(torch.ones(4), probability=bad, seed=42, step=1001, training=True)
