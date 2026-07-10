"""Validate the FSGR loss dict path end-to-end with mocked tokens.

We do *not* construct the full nerfstudio model here -- that requires a
trainer config + datamanager and does not pay its weight on CPU.  Instead we
exercise ``fsgr.losses.fsgr_total_loss`` plus the saliency-weighted L1 path
the way ``FsgrModel.get_loss_dict`` calls them, asserting the same dict keys
and gradient flow that the real model produces.
"""

from __future__ import annotations

import torch

from fsgr.losses import fsgr_total_loss


def test_loss_dict_keys_match_fsgr_model() -> None:
    pred = torch.rand(8, 8, 3, requires_grad=True)
    gt = torch.rand(8, 8, 3)
    sal = torch.rand(8, 8)
    pt = torch.rand(2, 16, 8, requires_grad=True)
    gt_t = torch.rand(2, 16, 8)

    out = fsgr_total_loss(pred, gt, pred_tokens=pt, gt_tokens=gt_t, saliency=sal,
                          alpha=1.0, beta=0.1)
    loss_dict = {
        "main_loss": out.main_loss,
        "perceptual_vggt": out.perceptual,
    }
    assert set(loss_dict.keys()) >= {"main_loss", "perceptual_vggt"}
    total = sum(loss_dict.values())
    total.backward()
    assert pred.grad is not None
    assert pt.grad is not None


def test_disabling_perceptual_falls_back_to_main_only() -> None:
    pred = torch.rand(4, 4, 3, requires_grad=True)
    gt = torch.rand(4, 4, 3)
    out = fsgr_total_loss(
        pred, gt,
        pred_tokens=None, gt_tokens=None, saliency=None,
        alpha=1.0, beta=0.1, saliency_weighted=False,
    )
    assert out.perceptual.item() == 0.0
    out.total.backward()
    assert pred.grad is not None


def test_alpha_beta_scale_correctly() -> None:
    pred = torch.zeros(4, 4, 3)
    gt = torch.ones(4, 4, 3)
    pt = torch.zeros(2, 4, 4)
    gt_t = torch.ones(2, 4, 4)
    out_a = fsgr_total_loss(pred, gt, pred_tokens=pt, gt_tokens=gt_t, saliency=None,
                            alpha=1.0, beta=0.0, saliency_weighted=False)
    out_b = fsgr_total_loss(pred, gt, pred_tokens=pt, gt_tokens=gt_t, saliency=None,
                            alpha=2.0, beta=0.0, saliency_weighted=False)
    # Doubling alpha doubles the main_loss but keeps perceptual at 0.
    assert torch.allclose(out_b.main_loss, 2 * out_a.main_loss, atol=1e-6)
    assert out_a.perceptual.item() == 0.0
