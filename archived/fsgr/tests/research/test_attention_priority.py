"""Check useful placement, controlled strength and gradient isolation of ADC maps."""
import json

import pytest
import torch
import torch.nn.functional as F

from fsgr.research.attention_priority import attention_error_priority


@pytest.mark.parametrize('mode', ['attention_error', 'error_only'])
def test_perfect_render_has_no_error_steered_growth(mode):
    image = torch.rand(19, 23, 3)
    priority, diag = attention_error_priority(torch.rand(37, 37), image, image, mode=mode)
    assert priority.shape == (19, 23)
    assert torch.count_nonzero(priority) == 0
    assert diag['perfect_reconstruction'] is True
    assert diag['priority_mean'] == 0


def test_static_attention_control_is_not_gated_or_reranked_by_error():
    attention = torch.tensor([[.1, .4], [.7, .9]])
    image = torch.zeros(8, 10, 3)
    expected = F.interpolate(attention[None,None], (8,10), mode='bilinear', align_corners=False)[0,0]
    result, diag = attention_error_priority(attention, image, image, mode='attention_only')
    torch.testing.assert_close(result, expected, rtol=0, atol=0)
    assert result.mean() > 0
    assert diag['zero_error_patches_suppressed'] is False


def test_rank_product_reorders_attention_by_current_error():
    attention = torch.tensor([[.9, .8], [.2, .1]])
    # Highest attention lies at a perfectly reconstructed patch and must not grow.
    error = torch.tensor([[0., .1], [.4, .2]])
    pred = error[...,None].expand(-1,-1,3).clone()
    gt = torch.zeros_like(pred)
    priority, _ = attention_error_priority(attention, pred, gt, patch_grid=(2,2))
    assert priority[0,0] == 0
    # Rank-product combines the two factors; this is not attention-only order.
    assert priority[1,0] > priority[1,1]
    assert priority[0,1] > priority[1,1]
    assert torch.isfinite(priority).all() and priority.min() >= 0 and priority.max() <= 1


def test_error_only_prioritizes_current_mismatch_and_keeps_ties_equal():
    error = torch.tensor([[.1,.5],[.5,.9]])
    pred = error[...,None].expand(-1,-1,3)
    priority, diag = attention_error_priority(torch.rand(5,5), pred, torch.zeros_like(pred),
                                             mode='error_only', patch_grid=(2,2))
    assert priority[0,1] == priority[1,0]
    assert priority[0,0] < priority[0,1] < priority[1,1]
    torch.testing.assert_close(priority, torch.tensor([[.125,.5],[.5,.875]]))
    assert diag['coarse_priority_mean'] == pytest.approx(.5)


def test_combination_matches_midrank_strength_without_exact_zero_regions():
    pred = torch.linspace(.05,.95,35).reshape(5,7,1).expand(-1,-1,3)
    attention = torch.linspace(.03,.97,35).reshape(5,7).flip(1)
    combined, diag = attention_error_priority(attention, pred, torch.zeros_like(pred), patch_grid=(5,7))
    error, _ = attention_error_priority(attention, pred, torch.zeros_like(pred),
                                       mode='error_only', patch_grid=(5,7))
    assert combined.mean() == pytest.approx(.5)
    assert error.mean() == pytest.approx(.5)
    assert diag['equal_gaussian_count_guaranteed'] is False
    assert diag['attention_probability'] is False


def test_constant_positive_error_does_not_manufacture_spatial_error_structure():
    pred = torch.full((9,11,3),.3)
    priority, diag = attention_error_priority(torch.ones(3,3), pred, torch.zeros_like(pred),
                                             mode='error_only')
    torch.testing.assert_close(priority, torch.full_like(priority,.5))
    assert diag['error_constant_on_grid'] is True


def test_shapes_coarse_pooling_and_json_diagnostics():
    pred = torch.rand(75,112,3)
    priority, diag = attention_error_priority(torch.rand(518,518), pred, torch.rand_like(pred))
    assert priority.shape == (75,112)
    assert diag['coarse_grid'] == [37,37]
    assert priority.dtype == torch.float32
    assert torch.isfinite(priority).all() and priority.min() >= 0 and priority.max() <= 1
    assert isinstance(json.dumps(diag, allow_nan=False),str)
    tiny, tiny_diag = attention_error_priority(torch.rand(518,518), pred[:3,:5], pred[:3,:5]+.2)
    assert tiny.shape == (3,5) and tiny_diag['coarse_grid'] == [3,5]


def test_priority_is_detached_and_does_not_change_rgb_gradient_or_rng():
    pred = torch.rand(13,17,3,requires_grad=True)
    gt = torch.rand_like(pred,requires_grad=True)
    attention = torch.rand(7,7,requires_grad=True)
    originals = [x.detach().clone() for x in [pred,gt,attention]]
    ordinary_loss = (pred-gt).abs().mean()
    expected = torch.autograd.grad(ordinary_loss,pred,retain_graph=True)[0]
    rng = torch.get_rng_state().clone()
    priority, diag = attention_error_priority(attention,pred,gt)
    actual = torch.autograd.grad(ordinary_loss,pred,retain_graph=True)[0]
    assert priority.requires_grad is False and priority.grad_fn is None
    torch.testing.assert_close(expected,actual,rtol=0,atol=0)
    assert torch.equal(torch.get_rng_state(),rng)
    assert pred.grad is None and gt.grad is None and attention.grad is None
    for value,original in zip([pred,gt,attention],originals):
        assert torch.equal(value,original)
    assert diag['detached'] is True


@pytest.mark.parametrize('bad', ['mode','shape','nan','attention_range','grid'])
def test_invalid_inputs_fail_clearly(bad):
    pred = torch.zeros(3,4,3)
    gt = torch.ones_like(pred)
    attention = torch.ones(7,7)
    kwargs = {}
    if bad == 'mode':kwargs['mode']='unknown'
    if bad == 'shape':gt=gt[:2]
    if bad == 'nan':pred[0,0,0]=float('nan')
    if bad == 'attention_range':attention[0,0]=-1
    if bad == 'grid':kwargs['patch_grid']=(0,37)
    with pytest.raises(ValueError):
        attention_error_priority(attention,pred,gt,**kwargs)
