from types import SimpleNamespace
import numpy as np
import pytest
import torch
from fsgr.research.geometry_initialization import initialize_from_training_points


class TinyScene:
    def __init__(self):
        self.gauss_params=torch.nn.ParameterDict({key:torch.nn.Parameter(torch.ones(4,width))
            for key,width in [('means',3),('scales',3),('quats',4),('features_dc',3),('features_rest',9),('opacities',1)]})
        for key,value in self.gauss_params.items():setattr(self,key,value)
        self.config=SimpleNamespace(sh_degree=3)

    def k_nearest_sklearn(self,means,k):
        xyz=means.cpu().numpy()
        distance=np.linalg.norm(xyz[:,None]-xyz[None],axis=-1)
        return np.sort(distance,axis=-1)[:,1:k+1],None


def test_geometric_initialization_preserves_native_capacity_and_non_geometry():
    xyz=np.arange(60,dtype=np.float32).reshape(20,3)/10
    rgb=np.full((20,3),128,np.uint8)
    model=TinyScene();state=torch.get_rng_state().clone()
    audit=initialize_from_training_points(model,xyz,rgb,42)
    assert audit['initial_count']==4 and audit['changed_groups']==['means','scales']
    assert torch.equal(state,torch.get_rng_state())
    assert torch.isfinite(model.scales).all()
    second=TinyScene();again=initialize_from_training_points(second,xyz,rgb,42)
    assert again==audit


def test_too_small_point_cloud_cannot_silently_change_primitive_budget():
    with pytest.raises(ValueError,match='native primitive count'):
        initialize_from_training_points(TinyScene(),np.ones((3,3)),np.ones((3,3)),42)
