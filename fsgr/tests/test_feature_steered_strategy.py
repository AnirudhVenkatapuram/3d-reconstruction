"""Tests for the saliency-modulated densify threshold.

We do *not* import gsplat -- only the threshold-modulation math, which is the
piece that needs an apples-to-apples sanity check vs splatfacto's stock
``DefaultStrategy``.
"""

from __future__ import annotations

import torch
import pytest
import torch.nn.functional as F

from fsgr.feature_steered_strategy import (
    modulated_grow_threshold,
    sample_saliency_at_means2d,
)


def test_threshold_zero_saliency_is_baseline() -> None:
    base = 0.0008
    n = 5
    saliency_sum = torch.zeros(n)
    count = torch.ones(n)
    thresh = modulated_grow_threshold(base, saliency_sum, count, saliency_lambda=2.0)
    assert torch.allclose(thresh, torch.full_like(thresh, base))


def test_threshold_high_saliency_is_lower() -> None:
    base = 0.0008
    saliency_sum = torch.tensor([0.0, 0.5, 1.0])
    count = torch.tensor([1.0, 1.0, 1.0])
    thresh = modulated_grow_threshold(base, saliency_sum, count, saliency_lambda=2.0)
    assert thresh[0] > thresh[1] > thresh[2]
    # base / (1 + 2 * 1.0) = base / 3
    assert torch.allclose(thresh[2], torch.tensor(base / 3.0), atol=1e-9)


def test_no_observations_falls_back_to_base() -> None:
    base = 0.0008
    saliency_sum = torch.tensor([0.0, 1.0])
    count = torch.tensor([0.0, 1.0])
    thresh = modulated_grow_threshold(base, saliency_sum, count, saliency_lambda=2.0)
    # FP32 round-trip from float -> tensor -> float introduces ~1e-10 drift; require close.
    assert abs(thresh[0].item() - base) < 1e-9


def test_lambda_zero_is_noop() -> None:
    base = 0.0008
    saliency_sum = torch.tensor([0.0, 1.0])
    count = torch.tensor([1.0, 1.0])
    thresh = modulated_grow_threshold(base, saliency_sum, count, saliency_lambda=0.0)
    assert torch.allclose(thresh, torch.full_like(thresh, base))


def test_sample_saliency_at_means2d() -> None:
    sal = torch.zeros(8, 8)
    sal[4, 4] = 1.0
    means = torch.tensor([[[4.0, 4.0], [-1.0, 0.0], [7.0, 7.0]]])  # (C=1, N=3, 2)
    sampled = sample_saliency_at_means2d(sal, means, width=8, height=8)
    assert sampled.shape == (1, 3)
    assert sampled[0, 0].item() > 0.5
    assert sampled[0, 1].item() == 0.0  # OOB


@pytest.mark.parametrize("width,height", [(252, 189), (504, 378), (1008, 756)])
def test_sample_saliency_matches_resized_loss_map(width, height):
    # A nonconstant map catches registration errors even when samples are in bounds.
    sal = torch.arange(35, dtype=torch.float32).reshape(5, 7) / 34
    points = torch.tensor([[0., 0.], [width-1., height-1.],
                           [width//2, height//2], [width-2., 1.]])
    resized = F.interpolate(sal[None, None], size=(height, width),
                            mode="bilinear", align_corners=False)[0, 0]
    expected = resized[points[:, 1].long(), points[:, 0].long()]
    actual = sample_saliency_at_means2d(sal, points, width, height)
    torch.testing.assert_close(actual, expected)


def test_sample_saliency_uses_render_bounds_with_smaller_cache():
    points = torch.tensor([[[800., 600.], [1007., 755.], [1008., 600.], [-1., 0.]]])
    actual = sample_saliency_at_means2d(torch.ones(518, 518), points, 1008, 756)
    torch.testing.assert_close(actual, torch.tensor([[1., 1., 0., 0.]]))


def test_sparse_guide_steps_average_only_actual_guide_observations():
    pytest.importorskip("gsplat")
    from fsgr.feature_steered_strategy import make_feature_steered_strategy
    strategy = make_feature_steered_strategy(absgrad=False, refine_scale2d_stop_iter=0)
    params = dict(means=torch.nn.Parameter(torch.zeros(2, 3)))
    state = strategy.initialize_state(scene_scale=1.)
    projected = torch.zeros(1, 2, 2, requires_grad=True)
    projected.grad = torch.ones_like(projected)
    info = dict(width=2, height=2, n_cameras=1, radii=torch.ones(1, 2),
                gaussian_ids=torch.arange(2), means2d=projected,
                saliency_map=torch.full((2,2), .8))
    strategy._update_state(params, state, info)
    info.pop("saliency_map")
    strategy._update_state(params, state, info)
    torch.testing.assert_close(state["count"], torch.full((2,), 2.))
    torch.testing.assert_close(state["saliency_count"], torch.ones(2))
    torch.testing.assert_close(state["saliency_sum"] / state["saliency_count"], torch.full((2,), .8))
