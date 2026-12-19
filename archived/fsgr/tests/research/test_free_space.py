import math
import pytest
import torch
from fsgr.research.free_space import sample_free_space, gaussian_empty_space_loss


def parameters():
    return {key:torch.nn.Parameter(value) for key,value in dict(
        means=torch.tensor([[0.,0.,0.]]),scales=torch.tensor([[0.,math.log(2),math.log(3)]]),
        quats=torch.tensor([[1.,0,0,0]]),opacities=torch.zeros(1,1)).items()}


def test_density_matches_anisotropic_gaussian_and_preserves_shape_rgb_gradients():
    values=parameters();point=torch.tensor([[1.,0,0]],requires_grad=True)
    loss=gaussian_empty_space_loss(values,point)
    torch.testing.assert_close(loss,torch.tensor(.5*math.exp(-.5)))
    loss.backward()
    assert values['means'].grad.abs().sum()>0 and values['opacities'].grad.abs().sum()>0
    assert values['scales'].grad is None and values['quats'].grad is None
    assert point.grad is None
    sum(value.square().sum() for value in values.values()).backward()
    assert values['scales'].grad is not None and values['quats'].grad is not None


def test_quaternion_rotation_and_translation_agree_with_world_density():
    values=parameters();point=torch.tensor([[1.,0,0]])
    with torch.no_grad():values['quats'].copy_(torch.tensor([[math.sqrt(.5),0,0,math.sqrt(.5)]]))
    rotated=gaussian_empty_space_loss(values,point)
    torch.testing.assert_close(rotated,torch.tensor(.5*math.exp(-.125)))
    with torch.no_grad():values['means'].add_(torch.tensor([[3.,4,5]]))
    torch.testing.assert_close(gaussian_empty_space_loss(values,point+torch.tensor([[3.,4,5]])),rotated)


def test_far_flat_gaussians_have_finite_loss_and_gradients():
    values=parameters()
    with torch.no_grad():values['scales'].fill_(-100)
    loss=gaussian_empty_space_loss(values,torch.tensor([[100.,100,100.]]),freeze_shape=False)
    loss.backward()
    assert torch.isfinite(loss) and all(value.grad is None or torch.isfinite(value.grad).all() for value in values.values())


def test_sampling_uses_only_masked_training_rays_without_changing_rng():
    depth=torch.ones(8,8);mask=torch.zeros_like(depth,dtype=torch.bool);mask[3,3]=True
    pose=torch.eye(4)[:3];intrinsic=torch.tensor([[4.,0,3.5],[0,4.,3.5],[0,0,1.]])
    state=torch.get_rng_state().clone()
    points,details=sample_free_space(depth,mask,pose,intrinsic,(8,8),seed=7,count=16)
    assert torch.equal(state,torch.get_rng_state())
    assert (details['pixel_x']==3).all() and (details['pixel_y']==3).all()
    assert (points[:,:2]==0).all() and (points[:,2]<-.01).all() and (points[:,2]>-.25).all()
    again,_=sample_free_space(depth,mask,pose,intrinsic,(8,8),seed=7,count=16)
    torch.testing.assert_close(points,again,rtol=0,atol=0)
    assert sample_free_space(depth,torch.zeros_like(mask),pose,intrinsic,(8,8),7) is None
