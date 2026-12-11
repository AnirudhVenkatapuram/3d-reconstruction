import math

import pytest
import torch

from fsgr.perceptual_objectives import regularized_wasserstein_loss


def test_wd_adapter_keeps_target_frozen_and_uses_explicit_sigma_units():
    class RecordingMetric(torch.nn.Module):
        def forward(self, pred, target, log2_sigma, num_scales):
            assert not self.training and not target.requires_grad
            assert num_scales == 3
            torch.testing.assert_close(log2_sigma, torch.full_like(log2_sigma, 2.))
            return (pred - target).square().mean()

    rgb = torch.full((32, 32, 3), .25, requires_grad=True)
    gt = torch.ones_like(rgb, requires_grad=True)
    original = (rgb - gt.detach()).abs().mean()
    metric = RecordingMetric()
    result = regularized_wasserstein_loss(metric, rgb, gt, original)
    expected = .028 * (.75 ** 2 + .75 / .09)
    assert math.isclose(float(result), expected, rel_tol=1e-6)
    result.backward()
    assert rgb.grad is not None and gt.grad is None


@pytest.mark.parametrize("sigma", [0, float("nan"), -1])
def test_wd_adapter_rejects_invalid_scale(sigma):
    rgb = torch.ones(32, 32, 3)
    with pytest.raises(ValueError):
        regularized_wasserstein_loss(None, rgb, rgb, rgb.mean(), sigma=sigma)
