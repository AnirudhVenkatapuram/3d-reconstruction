import torch
import pytest

from fsgr.research.appearance import AppearanceBank, combine_image_gradients, select_indices


def test_bank_starts_at_identity_and_bounds_arbitrary_updates():
    bank = AppearanceBank(torch.tensor([2, 4, 8]), epsilon=.05)
    assert not bank.coefficients.detach().any()
    x = torch.randn(3, 3, requires_grad=True) * 100
    delta = bank.bounded(x)
    assert delta.abs().max() <= .05
    delta.sum().backward()


def test_convex_compositing_respects_color_bound():
    torch.manual_seed(3)
    bank = AppearanceBank(torch.arange(12), .05)
    alpha = torch.rand(12)
    trans = torch.cumprod(torch.cat([torch.ones(1), 1-alpha[:-1]]), dim=0)
    weights = alpha * trans
    base = torch.rand(12, 3)
    changed = (base + bank.bounded(torch.randn_like(base)*5)).clamp_min(0)
    assert ((changed-base)*weights[:, None]).sum(0).abs().max() <= .050001


@pytest.mark.parametrize("conflict", [False, True])
def test_gradient_route_preserves_photo_descent_and_budget(conflict):
    p = torch.tensor([1., 2., 3.])
    f = torch.tensor([2., -4., 1.]) * (-1 if conflict else 1)
    total, log = combine_image_gradients(p, f, .25)
    extra = total-p
    assert (extra*p).sum() >= -1e-6
    assert extra.norm() <= .250001*p.norm()
    assert (total*p).sum() >= p.square().sum()-1e-6


def test_zero_photo_gradient_disables_feature_update():
    total, _ = combine_image_gradients(torch.zeros(4), torch.ones(4))
    torch.testing.assert_close(total, torch.zeros(4))


def test_selection_has_exact_budget_and_reproducible_random_control():
    scores = torch.tensor([1., 9., 2., 8.])
    assert set(select_indices(scores, 2, "utility").tolist()) == {1, 3}
    torch.testing.assert_close(select_indices(scores, 2, "random"), select_indices(scores, 2, "random"))
    with pytest.raises(ValueError):
        select_indices(scores, 5, "utility")
