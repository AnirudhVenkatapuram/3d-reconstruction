import pytest
import torch
from fsgr.research.camera_clearance import normalized_camera_distance


def test_variable_camera_radii_and_scene_scale_preserve_selection():
    points=torch.tensor([[.01,0,0],[.4,0,0],[1.95,0,0],[4.,0,0]])
    cameras=torch.tensor([[0.,0,0],[2.,0,0]])
    scales=torch.tensor([.2,.5])
    score=normalized_camera_distance(points,cameras,scales,chunk_size=2)
    torch.testing.assert_close(score,torch.tensor([.05,2.,.1,4.]),atol=1e-6,rtol=1e-6)
    assert (score<.25).tolist()==[True,False,True,False]
    torch.testing.assert_close(normalized_camera_distance(points*7,cameras*7,scales*7),score)


def test_invalid_prior_radius_is_rejected():
    with pytest.raises(ValueError,match='positive'):
        normalized_camera_distance(torch.ones(2,3),torch.zeros(1,3),torch.zeros(1))
