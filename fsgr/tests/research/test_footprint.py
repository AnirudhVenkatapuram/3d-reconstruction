import pytest
import torch

from fsgr.research.footprint import FootprintBank, load_identity_adam_state


@pytest.mark.parametrize('dimensions', [2, 4, 8])
def test_footprint_starts_at_exact_base_with_expected_capacity(dimensions):
    bank = FootprintBank(5, dimensions)
    log_scales = torch.randn(5, 3)
    logits = torch.randn(5, 1)
    quats = torch.randn(5, 4)
    scales, opacity, rotation = bank.transform(log_scales, logits, quats)
    assert sum(p.numel() for p in bank.parameters()) == 5 * dimensions
    torch.testing.assert_close(scales, log_scales.exp(), rtol=0, atol=0)
    torch.testing.assert_close(opacity, logits.sigmoid().squeeze(-1), rtol=0, atol=0)
    torch.testing.assert_close(rotation, quats, rtol=0, atol=0)


def test_isotropic_footprint_preserves_axis_ratios_and_separates_visibility():
    bank = FootprintBank(2, 2)
    logs = torch.tensor([[0., 1., 2.], [-2., 1., -1.]])
    opacity_logits = torch.zeros(2, 1)
    quats = torch.randn(2, 4)
    with torch.no_grad():
        bank.log_scale_offset.copy_(torch.tensor([[.2], [-.3]]))
        bank.opacity_offset.copy_(torch.tensor([[1.], [-1.]]))
    scales, opacity, rotation = bank.transform(logs, opacity_logits, quats)
    torch.testing.assert_close(scales[:, 1:] / scales[:, :1], (logs[:, 1:] - logs[:, :1]).exp())
    assert opacity[0] > .5 and opacity[1] < .5
    torch.testing.assert_close(rotation, quats)
    (scales.square().sum() + opacity.sum()).backward()
    assert bank.log_scale_offset.grad.abs().sum() > 0
    assert bank.opacity_offset.grad.abs().sum() > 0


def test_export_roundtrip_preserves_transforms_and_has_no_parameter_aliasing():
    bank = FootprintBank(3, 8).double()
    with torch.no_grad():
        for parameter in bank.parameters():
            parameter.normal_(std=.1)
    state = bank.export()
    restored = FootprintBank.from_export(state)
    inputs = [torch.randn(3, size, dtype=torch.float64) for size in [3, 1, 4]]
    for original, loaded in zip(bank.transform(*inputs), restored.transform(*inputs)):
        torch.testing.assert_close(original, loaded, rtol=0, atol=0)
    with torch.no_grad():
        restored.opacity_offset.add_(1)
    torch.testing.assert_close(bank.opacity_offset, state['state']['opacity_offset'])
    transformed = bank.transform(*inputs)
    sum(value.square().sum() for value in transformed).backward()
    assert all(parameter.grad is not None and parameter.grad.abs().sum() > 0 for parameter in bank.parameters())
    with pytest.raises(ValueError, match='topology'):
        bank.transform(torch.zeros(4, 3), *inputs[1:])


def test_footprint_uses_native_sh_and_training_render_mode(monkeypatch):
    from types import SimpleNamespace
    import gsplat
    from nerfstudio.models import splatfacto
    from fsgr.research.footprint import FootprintRenderer
    config = SimpleNamespace(camera_optimizer=SimpleNamespace(mode='off'), use_bilateral_grid=False,
        sh_degree=3, rasterize_mode='classic', use_absgrad=True, output_depth_during_training=False)
    parameters = {'means': torch.zeros(2, 3), 'quats': torch.ones(2, 4)}
    model = SimpleNamespace(config=config, gauss_params=parameters, scales=torch.zeros(2, 3),
        opacities=torch.zeros(2, 1), features_dc=torch.zeros(2, 3), features_rest=torch.zeros(2, 15, 3),
        background_color=torch.zeros(3))
    renderer = FootprintRenderer(model, FootprintBank(2, 2))
    monkeypatch.setattr(splatfacto, 'get_viewmat', lambda *a: torch.eye(4)[None])
    modes = []
    def raster(**kwargs):
        modes.append(kwargs['render_mode'])
        assert kwargs['colors'].shape == (2, 16, 3) and kwargs['sh_degree'] == 3
        assert kwargs['absgrad'] is True
        return torch.zeros(1, 2, 2, 4), torch.ones(1, 2, 2, 1), {}
    monkeypatch.setattr(gsplat, 'rasterization', raster)
    camera = SimpleNamespace(camera_to_worlds=torch.eye(4)[None, :3], width=torch.tensor([2]),
        height=torch.tensor([2]), get_intrinsics_matrices=lambda: torch.eye(3)[None])
    renderer(camera)
    renderer.eval(); renderer(camera)
    assert modes == ['RGB', 'RGB+ED']


def test_identity_adam_transfer_preserves_next_native_update_without_state_aliasing():
    native = torch.nn.Parameter(torch.tensor([[1., -2., .5]]))
    original = torch.optim.Adam([native], lr=.005, eps=1e-15)
    for gradient in [torch.tensor([[.2, -.3, .7]]), torch.tensor([[-.5, .1, .4]])]:
        native.grad = gradient; original.step(); original.zero_grad(set_to_none=True)
    base = native.detach().clone()
    offset = torch.nn.Parameter(torch.zeros_like(native))
    adapted = torch.optim.Adam([{'params':[offset], 'name':'scales'}], lr=.005, eps=1e-15)
    assert load_identity_adam_state(adapted, {'scales':original.state_dict()}) == ['scales']
    torch.testing.assert_close(adapted.state[offset]['exp_avg'], original.state[native]['exp_avg'])
    assert adapted.state[offset]['exp_avg'] is not original.state[native]['exp_avg']
    gradient = torch.tensor([[.6, .2, -.1]])
    native.grad = gradient.clone(); offset.grad = gradient.clone()
    original.step(); adapted.step()
    torch.testing.assert_close(base+offset, native, rtol=1e-7, atol=1e-7)
    torch.testing.assert_close(adapted.state[offset]['exp_avg'], original.state[native]['exp_avg'])
    assert float(adapted.state[offset]['step']) == float(original.state[native]['step']) == 3
    expected = original.state[native]['exp_avg'].clone()
    adapted.state[offset]['exp_avg'].add_(1)
    torch.testing.assert_close(original.state[native]['exp_avg'], expected)


def test_adam_transfer_rejects_tied_coordinates_and_mismatched_learning_rate():
    native = torch.nn.Parameter(torch.ones(2, 3))
    original = torch.optim.Adam([native], lr=.005, eps=1e-15)
    native.sum().backward(); original.step()
    scalar = torch.nn.Parameter(torch.zeros(2, 1))
    adapted = torch.optim.Adam([{'params':[scalar], 'name':'scales'}], lr=.005, eps=1e-15)
    with pytest.raises(ValueError, match='identity-shaped'):
        load_identity_adam_state(adapted, {'scales':original.state_dict()})
    vector = torch.nn.Parameter(torch.zeros(2, 3))
    adapted = torch.optim.Adam([{'params':[vector], 'name':'scales'}], lr=.02, eps=1e-15)
    with pytest.raises(ValueError, match='option mismatch'):
        load_identity_adam_state(adapted, {'scales':original.state_dict()})
