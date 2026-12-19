import torch

from ssas.losses import semantic_token_mse, ssas_total_loss


def test_semantic_token_mse():
    pred = torch.randn(64, 96, 8)
    tgt = torch.randn(4, 6, 8)
    loss = semantic_token_mse(pred, tgt)
    assert loss.ndim == 0


def test_ssas_total_loss():
    pred = torch.rand(8, 8, 3)
    gt = torch.rand(8, 8, 3)
    b = ssas_total_loss(pred, gt, rendered_sem=None, target_tokens=None, lpips_val=None)
    assert b.total.ndim == 0
