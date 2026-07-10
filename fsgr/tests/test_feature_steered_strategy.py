"""Tests for the saliency-modulated densify threshold.

We do *not* import gsplat -- only the threshold-modulation math, which is the
piece that needs an apples-to-apples sanity check vs splatfacto's stock
``DefaultStrategy``.
"""

from __future__ import annotations

import torch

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
