"""Tests for fsgr.losses."""

from __future__ import annotations

import torch

from fsgr.losses import (
    FsgrLossOutputs,
    fsgr_total_loss,
    perceptual_vggt,
    saliency_weighted_l1,
)


def test_saliency_weighted_l1_zero_saliency_is_l1() -> None:
    pred = torch.rand(8, 8, 3)
    gt = torch.rand(8, 8, 3)
    sal = torch.zeros(8, 8)
    base = (pred - gt).abs().mean()
    out = saliency_weighted_l1(pred, gt, sal, weight_lambda=1.0)
    assert torch.allclose(out, base, atol=1e-6)


def test_saliency_weighted_l1_none_is_l1() -> None:
    pred = torch.rand(8, 8, 3)
    gt = torch.rand(8, 8, 3)
    base = (pred - gt).abs().mean()
    out = saliency_weighted_l1(pred, gt, None, weight_lambda=5.0)
    assert torch.allclose(out, base, atol=1e-6)


def test_uniform_saliency_preserves_l1_scale() -> None:
    pred = torch.rand(8, 8, 3)
    gt = torch.zeros(8, 8, 3)
    sal_low = torch.full((8, 8), 0.0)
    sal_high = torch.full((8, 8), 1.0)
    low = saliency_weighted_l1(pred, gt, sal_low, weight_lambda=1.0)
    high = saliency_weighted_l1(pred, gt, sal_high, weight_lambda=1.0)
    torch.testing.assert_close(high, low)


def test_saliency_redistributes_weight_towards_local_error():
    pred = torch.zeros(2, 2, 3)
    pred[0, 0] = 1
    gt = torch.zeros_like(pred)
    sal = torch.zeros(2, 2)
    sal[0, 0] = 1
    assert saliency_weighted_l1(pred, gt, sal) > (pred-gt).abs().mean()


def test_legacy_saliency_scaling_is_explicitly_available():
    pred = torch.ones(2, 2, 3)
    loss = saliency_weighted_l1(pred, torch.zeros_like(pred), torch.ones(2, 2),
                               normalize_weights=False)
    torch.testing.assert_close(loss, torch.tensor(2.))


def test_saliency_weighted_l1_resizes_saliency() -> None:
    pred = torch.rand(8, 8, 3)
    gt = torch.zeros_like(pred)
    sal = torch.rand(4, 4)  # different size
    out = saliency_weighted_l1(pred, gt, sal, weight_lambda=1.0)
    assert out.dim() == 0  # scalar
    assert out.item() > 0


def test_perceptual_vggt_zero_when_equal() -> None:
    a = torch.rand(2, 16, 8)
    out = perceptual_vggt(a, a)
    assert out.item() == pytest_approx(0.0)


def test_perceptual_vggt_positive_when_different() -> None:
    a = torch.rand(2, 16, 8)
    b = torch.rand(2, 16, 8)
    assert perceptual_vggt(a, b).item() > 0.0


def test_fsgr_total_loss_dict() -> None:
    pred = torch.rand(8, 8, 3, requires_grad=True)
    gt = torch.rand(8, 8, 3)
    sal = torch.rand(8, 8)
    pt = torch.rand(2, 16, 8)
    gt_t = torch.rand(2, 16, 8)
    out = fsgr_total_loss(pred, gt, pred_tokens=pt, gt_tokens=gt_t, saliency=sal,
                          alpha=1.0, beta=0.5)
    assert isinstance(out, FsgrLossOutputs)
    assert out.main_loss.dim() == 0
    assert out.perceptual.dim() == 0
    assert out.total.dim() == 0
    out.total.backward()
    assert pred.grad is not None
    assert pred.grad.abs().sum().item() > 0.0


def test_fsgr_total_loss_skips_perceptual_when_none() -> None:
    pred = torch.rand(8, 8, 3, requires_grad=True)
    gt = torch.rand(8, 8, 3)
    out = fsgr_total_loss(pred, gt, pred_tokens=None, gt_tokens=None, saliency=None)
    assert out.perceptual.item() == 0.0


# pytest's stock approx, lazy-imported so this file's import time is minimal
def pytest_approx(val: float):
    import pytest as _p

    return _p.approx(val, abs=1e-6)
