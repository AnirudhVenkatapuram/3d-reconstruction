"""Check the actual frozen-guide wrapper rather than independent token leaves."""
import sys
from types import ModuleType

import pytest
import torch

from fsgr.feature_extraction import select_perceptual_tokens
from fsgr.losses import perceptual_vggt
from fsgr.vggt_backbone import load_frozen_vggt, vggt_aggregate


@pytest.mark.parametrize("checkpoint_forward", [False, True])
def test_frozen_guide_perceptual_gradient_reaches_rgb(fake_vggt, checkpoint_forward):
    fake_vggt.eval().requires_grad_(False)
    rgb = torch.rand(1, 1, 3, 28, 28, requires_grad=True)
    with torch.no_grad():
        layers, start = vggt_aggregate(fake_vggt, torch.zeros_like(rgb))
        target = select_perceptual_tokens(layers, start)
    layers, start = vggt_aggregate(fake_vggt, rgb, checkpoint_forward=checkpoint_forward)
    loss = perceptual_vggt(select_perceptual_tokens(layers, start), target)
    loss.backward()
    assert rgb.grad is not None and rgb.grad.norm() > 0
    assert not fake_vggt.training
    assert all(p.grad is None and not p.requires_grad for p in fake_vggt.parameters())


def test_beta_changes_image_gradient(fake_vggt):
    fake_vggt.eval().requires_grad_(False)
    rgb = torch.rand(1, 1, 3, 28, 28, requires_grad=True)
    with torch.no_grad():
        layers, start = vggt_aggregate(fake_vggt, torch.zeros_like(rgb))
        target = select_perceptual_tokens(layers, start)
    layers, start = vggt_aggregate(fake_vggt, rgb)
    perceptual = perceptual_vggt(select_perceptual_tokens(layers, start), target)
    base = rgb.mean()
    g0 = torch.autograd.grad(base, rgb, retain_graph=True)[0]
    g1 = torch.autograd.grad(base + .1 * perceptual, rgb, retain_graph=True)[0]
    g2 = torch.autograd.grad(base + .2 * perceptual, rgb)[0]
    assert (g1-g0).norm() > 0
    torch.testing.assert_close(g2-g0, 2*(g1-g0))


@pytest.fixture
def unavailable_hub(monkeypatch):
    class FakePretrained(torch.nn.Module):
        def __init__(self, **kwargs):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.ones(2))

        @classmethod
        def from_pretrained(cls, checkpoint):
            raise OSError("offline")

    for name in ("vggt", "vggt.models", "vggt.models.vggt"):
        monkeypatch.setitem(sys.modules, name, ModuleType(name))
    sys.modules["vggt.models.vggt"].VGGT = FakePretrained
    return FakePretrained


def test_failed_hub_load_does_not_use_random_weights(unavailable_hub):
    with pytest.raises(RuntimeError, match="Could not load pretrained"):
        load_frozen_vggt("missing/repository", device=torch.device("cpu"))


def test_local_weights_load_and_freeze(unavailable_hub, tmp_path):
    path = tmp_path / "weights.pt"
    torch.save({"model": {"weight": torch.tensor([2., 3.])}}, path)
    model = load_frozen_vggt(str(path), device=torch.device("cpu"))
    torch.testing.assert_close(model.weight, torch.tensor([2., 3.]))
    assert not model.training and not model.weight.requires_grad


def test_incomplete_local_weights_are_rejected(unavailable_hub, tmp_path):
    path = tmp_path / "weights.pt"
    torch.save({}, path)
    with pytest.raises(RuntimeError, match="Missing key"):
        load_frozen_vggt(str(path), device=torch.device("cpu"))
