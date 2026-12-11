import pytest
import torch
from torchmetrics.functional.image import structural_similarity_index_measure
from fsgr.research.render_consistency import render_consistency


def ssim(a,b):
    return structural_similarity_index_measure(a,b,data_range=1.)


def test_identical_views_have_zero_loss():
    x=torch.linspace(.05,.95,32*32*3).reshape(32,32,3)
    assert torch.allclose(render_consistency(x,x.clone(),ssim),torch.tensor(0.),atol=1e-6)


def test_both_render_branches_receive_finite_nonzero_gradients():
    a=torch.full((32,32,3),.3,requires_grad=True)
    b=torch.full((32,32,3),.4,requires_grad=True)
    loss=render_consistency(a,b,ssim);loss.backward()
    assert torch.isfinite(loss) and loss>0
    for x in [a,b]:assert x.grad is not None and torch.isfinite(x.grad).all() and x.grad.norm()>0


def test_no_input_mutation_or_global_rng_use():
    a=torch.rand(32,32,3);b=torch.rand(32,32,3);aa=a.clone();bb=b.clone();rng=torch.get_rng_state().clone()
    render_consistency(a,b,ssim)
    assert torch.equal(a,aa) and torch.equal(b,bb) and torch.equal(rng,torch.get_rng_state())


@pytest.mark.parametrize('weight',[-.1,1.1,float('nan')])
def test_invalid_weight_rejected(weight):
    with pytest.raises(ValueError):render_consistency(torch.zeros(12,12,3),torch.zeros(12,12,3),ssim,ssim_weight=weight)


def test_mismatched_render_coordinates_rejected():
    with pytest.raises(ValueError):render_consistency(torch.zeros(12,12,3),torch.zeros(12,13,3),ssim)
