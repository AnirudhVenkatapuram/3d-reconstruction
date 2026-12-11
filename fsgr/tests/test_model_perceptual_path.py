"""Exercise the production render-resize/guide path without a GPU renderer."""
import pytest
import torch

pytest.importorskip("nerfstudio")
from fsgr.config import FsgrModelConfig
from fsgr.model import FsgrModel
from fsgr.losses import perceptual_vggt
from nerfstudio.models.splatfacto import SplatfactoModel


def test_model_perceptual_path_preserves_rgb_gradient_and_guide_eval(fake_vggt):
    model = FsgrModel.__new__(FsgrModel)
    torch.nn.Module.__init__(model)
    model.config = FsgrModelConfig(perceptual_render_size=28)
    model._vggt = fake_vggt.requires_grad_(False)
    model.train()
    assert fake_vggt.training
    rgb = torch.rand(56, 42, 3, requires_grad=True)
    target = model._render_perceptual_tokens(torch.zeros_like(rgb)).detach()
    loss = perceptual_vggt(model._render_perceptual_tokens(rgb), target)
    loss.backward()
    assert rgb.grad is not None and rgb.grad.norm() > 0
    assert not fake_vggt.training
    assert all(p.grad is None for p in fake_vggt.parameters())


def test_post_optimizer_callback_releases_only_consumed_parameter_gradients(monkeypatch):
    model = FsgrModel.__new__(FsgrModel)
    torch.nn.Module.__init__(model)
    model.gauss_params = torch.nn.ParameterDict({"means": torch.nn.Parameter(torch.ones(2, 3))})
    optimizer = torch.optim.Adam(model.gauss_params.values(), lr=.01)
    model.gauss_params["means"].sum().backward()
    optimizer.step()
    expected = model.gauss_params["means"].detach().clone()
    means2d = torch.ones(1, 2, 2, requires_grad=True)
    means2d.grad = torch.full_like(means2d, .2)
    model.info = {"means2d": means2d}
    called = []

    def parent_callback(self, step):
        assert self.gauss_params["means"].grad is None
        torch.testing.assert_close(self.info["means2d"].grad, torch.full_like(means2d, .2))
        called.append(step)

    monkeypatch.setattr(SplatfactoModel, "step_post_backward", parent_callback)
    model.step_post_backward(100)
    torch.testing.assert_close(model.gauss_params["means"], expected)
    assert optimizer.state[model.gauss_params["means"]]["step"].item() == 1
    assert called == [100]


def test_native_strategy_keeps_native_gradient_lifecycle(monkeypatch):
    model = FsgrModel.__new__(FsgrModel)
    torch.nn.Module.__init__(model)
    model._using_feature_strategy = False
    model.gauss_params = torch.nn.ParameterDict({"means": torch.nn.Parameter(torch.ones(2, 3))})
    model.gauss_params["means"].sum().backward()
    called = []
    def parent_callback(self, step):
        assert self.gauss_params["means"].grad is not None
        called.append(step)
    monkeypatch.setattr(SplatfactoModel, "step_post_backward", parent_callback)
    model.step_post_backward(100)
    assert called == [100]


def test_disabled_feature_control_matches_stock_loss_and_rgb_gradient():
    from torchmetrics.image import StructuralSimilarityIndexMeasure

    model = FsgrModel.__new__(FsgrModel)
    torch.nn.Module.__init__(model)
    model.config = FsgrModelConfig(saliency_weighted_l1=False, enable_perceptual_loss=False,
                                  beta=0, densify_saliency_lambda=0, num_downscales=0)
    model.device_indicator_param = torch.nn.Parameter(torch.empty(0), requires_grad=False)
    model.ssim = StructuralSimilarityIndexMeasure(data_range=1.)
    model.step = 10
    model._last_guide = None
    model._feature_cache = None
    model.eval()
    gt = torch.rand(32, 32, 3)
    baseline = torch.rand_like(gt, requires_grad=True)
    control = baseline.detach().clone().requires_grad_(True)
    stock = sum(SplatfactoModel.get_loss_dict(model, {"rgb": baseline, "background": torch.zeros(3)},
                                             {"image": gt}).values())
    fsgr = sum(model.get_loss_dict({"rgb": control, "background": torch.zeros(3)}, {"image": gt}).values())
    torch.testing.assert_close(stock, fsgr)
    stock_grad = torch.autograd.grad(stock, baseline)[0]
    control_grad = torch.autograd.grad(fsgr, control)[0]
    torch.testing.assert_close(stock_grad, control_grad, atol=0, rtol=0)
    torch.testing.assert_close(stock, fsgr, atol=0, rtol=0)


def test_depth_control_sends_gradients_to_rendered_geometry_not_teacher_or_rgb():
    from types import SimpleNamespace
    from torchmetrics.image import StructuralSimilarityIndexMeasure
    model = FsgrModel.__new__(FsgrModel)
    torch.nn.Module.__init__(model)
    model.config = FsgrModelConfig(guidance_mode="depth", saliency_weighted_l1=False,
        beta=0, densify_saliency_lambda=0, enable_perceptual_loss=False, num_downscales=0)
    model.device_indicator_param = torch.nn.Parameter(torch.empty(0), requires_grad=False)
    model.ssim = StructuralSimilarityIndexMeasure(data_range=1.)
    model.camera_optimizer = SimpleNamespace(get_loss_dict=lambda losses: None)
    target = torch.rand(64, 64)+1
    model._depth_cache = SimpleNamespace(load=lambda stem, device:(target, torch.ones_like(target, dtype=torch.bool)))
    model._idx_to_stem = {0:"a"}
    model.step = 2000
    rgb = torch.rand(32, 32, 3, requires_grad=True)
    depth = torch.rand(32, 32, 1, requires_grad=True)
    outputs = dict(rgb=rgb, depth=depth, background=torch.zeros(3))
    model.train()
    losses = model.get_loss_dict(outputs, dict(image=rgb.detach(), image_idx=0))
    losses["depth_prior"].backward()
    assert depth.grad is not None and torch.isfinite(depth.grad).all() and depth.grad.norm()>0
    assert rgb.grad is None and target.grad is None
    model.step = 500
    assert "depth_prior" not in model.get_loss_dict(outputs, dict(image=rgb.detach(), image_idx=0))
    model.step = 2000
    model._depth_cache = SimpleNamespace(load=lambda stem, device:(target, torch.zeros_like(target, dtype=torch.bool)))
    skipped = model.get_loss_dict(outputs, dict(image=rgb.detach(), image_idx=0))
    assert "depth_prior" not in skipped and skipped["main_loss"].requires_grad


@pytest.mark.parametrize("source", ["matched_gt", "cached"])
def test_training_loss_target_alignment_and_legacy_switch(fake_vggt, source):
    from types import SimpleNamespace
    from torchmetrics.image import StructuralSimilarityIndexMeasure

    model = FsgrModel.__new__(FsgrModel)
    torch.nn.Module.__init__(model)
    model.config = FsgrModelConfig(perceptual_render_size=28, num_downscales=0,
                                  saliency_weighted_l1=False,
                                  perceptual_target_source=source)
    model.device_indicator_param = torch.nn.Parameter(torch.empty(0), requires_grad=False)
    model._vggt = fake_vggt.requires_grad_(False)
    model.ssim = StructuralSimilarityIndexMeasure(data_range=1.)
    model.step = 10
    model.eval()
    gt = torch.rand(32, 32, 3, requires_grad=True)
    pred = gt.detach().clone().requires_grad_(True)
    # Simulate cached tokens from an incompatible GT preprocessing path.
    model._last_guide = SimpleNamespace(saliency=None,
        tokens=model._render_perceptual_tokens(torch.zeros_like(gt)).detach())
    losses = model.get_loss_dict({"rgb": pred, "background": torch.zeros(3)}, {"image": gt})
    if source == "matched_gt":
        assert abs(float(losses["perceptual_vggt"])) < 1e-6
    else:
        assert float(losses["perceptual_vggt"]) > .01
    losses["perceptual_vggt"].backward()
    assert pred.grad is not None
    assert gt.grad is None
    assert all(p.grad is None for p in fake_vggt.parameters())
