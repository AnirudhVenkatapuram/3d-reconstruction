"""Stability and intervention invariants for experimental residual guidance."""
import pytest
import torch

from fsgr.residual_guidance import (
    budget_feature_gradient, cap_growth_candidates, guidance_schedule,
    normalized_feature_error, residual_priority,
)


def test_feature_error_is_scale_invariant_and_target_is_frozen():
    pred = torch.randn(1, 1, 4, 8, requires_grad=True)
    target = torch.randn_like(pred, requires_grad=True)
    value, spatial = normalized_feature_error([pred], [target], (2, 2), (7, 9))
    rescaled, _ = normalized_feature_error([pred * 100], [target * .01], (2, 2), (7, 9))
    torch.testing.assert_close(value, rescaled)
    assert spatial.shape == (7, 9) and not spatial.requires_grad
    value.backward()
    assert pred.grad is not None and pred.grad.norm() > 0
    assert target.grad is None


def test_equal_reference_and_zero_tokens_have_zero_error():
    tokens = torch.randn(1, 1, 4, 8)
    zeros = torch.zeros_like(tokens)
    for x in (tokens, zeros):
        loss, spatial = normalized_feature_error([x, x], [x, x], (2, 2), (7, 9))
        assert loss == 0 and torch.count_nonzero(spatial) == 0


def test_priority_requires_both_errors_and_does_not_promote_noise():
    gt = torch.zeros(7, 9, 3)
    error = torch.ones(7, 9)
    assert residual_priority(error, gt, gt).count_nonzero() == 0
    assert residual_priority(error * 0, gt + .1, gt).count_nonzero() == 0
    tiny = residual_priority(error * 1e-7, gt + 1e-7, gt)
    assert tiny.max() < 1e-10
    priority = residual_priority(error, gt + .1, gt)
    assert 0 < priority.min() <= priority.max() < 1
    assert not priority.requires_grad


@pytest.mark.parametrize("photo_scale,feature_scale", [(1., 1000.), (1., .0001), (0., 1000.)])
def test_budget_caps_true_backward_without_amplifying(photo_scale, feature_scale):
    rgb = torch.rand(4, 5, 3, requires_grad=True)
    photo = photo_scale * rgb.square().mean()
    feature = feature_scale * (rgb - 1).square().mean()
    photo_grad = torch.autograd.grad(photo, rgb, retain_graph=True)[0]
    original = torch.autograd.grad(feature, rgb, retain_graph=True)[0]
    bounded, diagnostics = budget_feature_gradient(photo, feature, rgb, .1)
    feature_grad = torch.autograd.grad(bounded, rgb, retain_graph=True)[0]
    assert feature_grad.norm() <= .1 * photo_grad.norm() + 1e-7
    assert feature_grad.norm() <= original.norm() + 1e-7
    assert 0 <= diagnostics["feature_gradient_scale"] <= 1
    (photo + bounded).backward()
    torch.testing.assert_close(rgb.grad, photo_grad + feature_grad)


def test_schedule_and_shared_growth_budget():
    assert [guidance_schedule(s, 10, 10) for s in (0, 10, 15, 20, 30)] == [0, 0, .5, 1, 1]
    clone = torch.tensor([True, False, True, False])
    split = ~clone
    c, s = cap_growth_candidates(clone, split, torch.tensor([1., 3., 2., 4.]), 2)
    assert not c.any()
    torch.testing.assert_close(s, split)
    c, s = cap_growth_candidates(clone, split, torch.ones(4), 0)
    assert not (c | s).any()


def test_budget_rejects_nonfinite_gradient():
    rgb = torch.ones(2, requires_grad=True)
    with pytest.raises(FloatingPointError):
        budget_feature_gradient(rgb.sum(), (rgb * float("nan")).sum(), rgb, .1)


def test_production_residual_path_matches_stock_warmup_and_caps_active_guide(fake_vggt):
    pytest.importorskip("nerfstudio")
    from nerfstudio.models.splatfacto import SplatfactoModel
    from torchmetrics.image import StructuralSimilarityIndexMeasure
    from fsgr.config import FsgrModelConfig
    from fsgr.model import FsgrModel

    model = FsgrModel.__new__(FsgrModel)
    torch.nn.Module.__init__(model)
    model.config = FsgrModelConfig(guidance_mode="residual", perceptual_render_size=28,
                                   num_downscales=0, beta=1., guidance_warmup_steps=10,
                                   guidance_ramp_steps=10)
    model.device_indicator_param = torch.nn.Parameter(torch.empty(0), requires_grad=False)
    model._vggt = fake_vggt.requires_grad_(False)
    model.ssim = StructuralSimilarityIndexMeasure(data_range=1.)
    model.info = {"saliency_map": torch.ones(1)}
    model.eval()
    rgb = torch.rand(32, 32, 3, requires_grad=True)
    gt = torch.rand_like(rgb)
    outputs = {"rgb": rgb, "background": torch.zeros(3)}
    stock = SplatfactoModel.get_loss_dict(model, outputs, {"image": gt})
    model.step = 0
    warmup = model.get_loss_dict(outputs, {"image": gt})
    assert stock.keys() == warmup.keys()
    for key in stock:
        torch.testing.assert_close(stock[key], warmup[key])
    assert "saliency_map" not in model.info
    model.step = 30
    losses = model.get_loss_dict(outputs, {"image": gt})
    photo_grad = torch.autograd.grad(losses["main_loss"], rgb, retain_graph=True)[0]
    guide_grad = torch.autograd.grad(losses["perceptual_vggt"], rgb, retain_graph=True)[0]
    assert guide_grad.norm() > 0
    assert guide_grad.norm() <= .1 * photo_grad.norm() + 1e-7
    sum(losses.values()).backward()
    assert torch.isfinite(rgb.grad).all()
    assert all(p.grad is None for p in fake_vggt.parameters())
    from types import SimpleNamespace
    model.camera_optimizer = SimpleNamespace(get_loss_dict=lambda loss_dict: None)
    model.train()
    model.get_loss_dict(outputs, {"image": gt})
    assert "saliency_map" in model.info
    assert model.info["saliency_map"].mean() > 0
    assert not model.info["saliency_map"].requires_grad
    model.get_loss_dict(outputs, {"image": rgb.detach().clone()})
    assert model.info["saliency_map"].max() < 1e-7
    # No stale guide is sent to ADC when this step skips the guide forward.
    model.config.perceptual_every_n_steps = 5
    model.step = 31
    model.info["saliency_map"] = torch.ones(1)
    skipped = model.get_loss_dict(outputs, {"image": gt})
    assert "perceptual_vggt" not in skipped and "saliency_map" not in model.info
    # Allocation-only guidance builds no image-feature backward graph and
    # stops guide inference once the declared density window closes.
    original_forward = fake_vggt.aggregator.forward
    flags = []
    def checked_forward(images):
        flags.append(torch.is_grad_enabled())
        return original_forward(images)
    fake_vggt.aggregator.forward = checked_forward
    model.config.beta = 0
    model.config.perceptual_every_n_steps = 1
    model.config.stop_split_at = 40000
    allocation = model.get_loss_dict(outputs, {"image": gt})
    assert flags == [False, False]
    assert not allocation["perceptual_vggt"].requires_grad
    assert "saliency_map" in model.info
    model.config.stop_split_at = model.step
    stopped = model.get_loss_dict(outputs, {"image": gt})
    assert flags == [False, False]
    assert "perceptual_vggt" not in stopped and "saliency_map" not in model.info


def test_sparse_vggt_outputs_select_only_materialized_layers(fake_vggt):
    pytest.importorskip("nerfstudio")
    from fsgr.config import FsgrModelConfig
    from fsgr.model import FsgrModel

    original = fake_vggt.aggregator.forward
    def sparse(images):
        tensors, start = original(images)
        return [None, tensors[0], None, tensors[-1]], start
    fake_vggt.aggregator.forward = sparse
    model = FsgrModel.__new__(FsgrModel)
    torch.nn.Module.__init__(model)
    model.config = FsgrModelConfig(perceptual_render_size=28, guidance_mode="residual")
    model._vggt = fake_vggt.requires_grad_(False)
    rgb = torch.rand(32, 32, 3, requires_grad=True)
    selected = model._render_residual_features(rgb)
    assert model._residual_layer_indices == [1, 3]
    assert len(selected) == 2
    sum(t.square().mean() for t in selected).backward()
    assert rgb.grad is not None and torch.isfinite(rgb.grad).all()


def test_real_gsplat_growth_ops_obey_shared_ceiling_on_cpu():
    pytest.importorskip("gsplat")
    from fsgr.feature_steered_strategy import make_feature_steered_strategy

    params = {
        "means": torch.nn.Parameter(torch.randn(4, 3)),
        "quats": torch.nn.Parameter(torch.tensor([[1., 0, 0, 0]]).repeat(4, 1)),
        "scales": torch.nn.Parameter(torch.tensor([[.001]*3, [.03]*3, [.001]*3, [.03]*3]).log()),
        "opacities": torch.nn.Parameter(torch.zeros(4)),
    }
    opts = {name:torch.optim.Adam([parameter], lr=.001) for name, parameter in params.items()}
    strategy = make_feature_steered_strategy(max_gaussians=5, grow_grad2d=.001,
                                            grow_scale3d=.01, refine_scale2d_stop_iter=0)
    state = strategy.initialize_state(scene_scale=1.)
    state.update(count=torch.ones(4), grad2d=torch.tensor([.01, .02, .03, .04]),
                 saliency_sum=torch.zeros(4))
    duplicates, splits = strategy._grow_gs(params, opts, state, step=10)
    assert duplicates == 0 and splits == 1 and len(params["means"]) == 5
    assert state["saliency_sum"].shape == (5,)
    duplicates, splits = strategy._grow_gs(params, opts, state, step=11)
    assert duplicates == splits == 0 and len(params["means"]) == 5
    assert all(opt.param_groups[0]["params"][0] is params[name] for name,opt in opts.items())


def test_combined_objective_budgets_vggt_against_native_photo_not_wd(fake_vggt):
    pytest.importorskip("nerfstudio")
    from nerfstudio.models.splatfacto import SplatfactoModel
    from torchmetrics.image import StructuralSimilarityIndexMeasure
    from fsgr.config import FsgrModelConfig
    from fsgr.model import FsgrModel

    class StrongWD(torch.nn.Module):
        def forward(self, rgb, gt, sigma, num_scales):
            return 1000 * (rgb-gt).square().mean()

    model = FsgrModel.__new__(FsgrModel)
    torch.nn.Module.__init__(model)
    model.config = FsgrModelConfig(guidance_mode="residual", reconstruction_objective="wd_r",
        saliency_weighted_l1=False, perceptual_render_size=28, num_downscales=0, beta=1.)
    model.device_indicator_param = torch.nn.Parameter(torch.empty(0), requires_grad=False)
    model._vggt = fake_vggt.requires_grad_(False)
    model._wd_metric = StrongWD()
    model.ssim = StructuralSimilarityIndexMeasure(data_range=1.)
    model.info = {}
    model.step = 30000
    model.eval()
    rgb = torch.rand(32, 32, 3, requires_grad=True)
    gt = torch.rand_like(rgb)
    outputs = dict(rgb=rgb, background=torch.zeros(3))
    native = SplatfactoModel.get_loss_dict(model, outputs, dict(image=gt))["main_loss"]
    native_grad = torch.autograd.grad(native, rgb)[0]
    losses = model.get_loss_dict(outputs, dict(image=gt))
    guide_grad = torch.autograd.grad(losses["perceptual_vggt"], rgb, retain_graph=True)[0]
    assert guide_grad.norm() > 0
    assert guide_grad.norm() <= .1 * native_grad.norm() + 1e-7
    sum(losses.values()).backward()
    assert torch.isfinite(rgb.grad).all()
