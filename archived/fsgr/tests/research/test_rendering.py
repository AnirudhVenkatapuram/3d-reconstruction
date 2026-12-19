"""Device-transfer regression without constructing a CUDA rasterizer."""
from types import SimpleNamespace
import pytest
import torch

pytest.importorskip("nerfstudio")
import gsplat
from fsgr.research.rendering import FrozenRenderer


def test_intrinsics_are_transferred_to_the_geometry_device(monkeypatch):
    from nerfstudio.models import splatfacto
    # This test mocks CUDA rasterization and checks a device transfer. Run
    # view-matrix math eagerly instead of spawning an unrelated C++ compiler
    # pool on a CPU login node. Real compilation is exercised by Slurm runs.
    viewmat=splatfacto.get_viewmat
    monkeypatch.setattr(splatfacto,"get_viewmat",getattr(viewmat,"_torchdynamo_orig_callable",viewmat))
    called=[]
    class Intrinsics:
        def to(self,device):
            called.append(device)
            return torch.eye(3)[None].to(device)
    camera=SimpleNamespace(camera_to_worlds=torch.eye(4)[None,:3],width=torch.tensor([2]),
        height=torch.tensor([2]),get_intrinsics_matrices=lambda:Intrinsics())
    renderer=FrozenRenderer.__new__(FrozenRenderer)
    torch.nn.Module.__init__(renderer)
    renderer.means=torch.zeros(2,3);renderer.quats=torch.ones(2,4)
    renderer.scales=torch.ones(2,3);renderer.opacities=torch.ones(2)
    renderer.background=torch.zeros(3);renderer.mode="classic"
    monkeypatch.setattr(renderer,"colors",lambda *a:torch.zeros(2,3))
    def raster(**kwargs):
        assert isinstance(kwargs['Ks'],torch.Tensor)
        assert kwargs['Ks'].device==renderer.means.device
        return torch.zeros(1,2,2,4),torch.ones(1,2,2,1),{}
    monkeypatch.setattr(gsplat,"rasterization",raster)
    assert renderer(camera).shape==(2,2,3)
    assert called==[renderer.means.device]
