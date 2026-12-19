"""SSAS loss terms (CPU-testable)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional

import torch
import torch.nn.functional as F

from .raster.semantic_pool import pool_to_token_grid


def photo_loss(
    pred: torch.Tensor,
    gt: torch.Tensor,
    *,
    ssim_lambda: float = 0.2,
    ssim_fn=None,
) -> torch.Tensor:
    l1 = (pred.float() - gt.float()).abs().mean()
    if ssim_fn is None or ssim_lambda <= 0:
        return l1
    sim = ssim_fn(pred.permute(2, 0, 1)[None], gt.permute(2, 0, 1)[None])
    return (1 - ssim_lambda) * l1 + ssim_lambda * (1 - sim)


def semantic_token_mse(
    rendered_hwc: torch.Tensor,
    target_tokens: torch.Tensor,
) -> torch.Tensor:
    """Pool rendered (H,W,C) to target (Hp,Wp,D); MSE."""
    hp, wp, d = target_tokens.shape
    c = rendered_hwc.shape[-1]
    if c != d:
        # project rendered channels to D with slice or pad
        if c > d:
            rendered_hwc = rendered_hwc[..., :d]
        else:
            pad = torch.zeros(*rendered_hwc.shape[:2], d - c, device=rendered_hwc.device, dtype=rendered_hwc.dtype)
            rendered_hwc = torch.cat([rendered_hwc, pad], dim=-1)
    pooled = pool_to_token_grid(rendered_hwc, hp, wp)
    return F.mse_loss(pooled, target_tokens.float())


@dataclass
class SsasLossBundle:
    main_loss: torch.Tensor
    semantic: torch.Tensor
    lpips: torch.Tensor
    total: torch.Tensor

    def as_dict(self) -> Dict[str, torch.Tensor]:
        return {
            "main_loss": self.main_loss,
            "semantic": self.semantic,
            "lpips": self.lpips,
        }


def ssas_total_loss(
    pred_img: torch.Tensor,
    gt_img: torch.Tensor,
    *,
    rendered_sem: Optional[torch.Tensor],
    target_tokens: Optional[torch.Tensor],
    lpips_val: Optional[torch.Tensor],
    lambda_semantic: float = 0.05,
    lambda_lpips: float = 0.05,
    ssim_lambda: float = 0.2,
    ssim_fn=None,
) -> SsasLossBundle:
    main = photo_loss(pred_img, gt_img, ssim_lambda=ssim_lambda, ssim_fn=ssim_fn)
    if rendered_sem is not None and target_tokens is not None:
        sem = semantic_token_mse(rendered_sem, target_tokens)
    else:
        sem = pred_img.new_zeros(())
    if lpips_val is None:
        lp = pred_img.new_zeros(())
    else:
        lp = lpips_val
    total = main + lambda_semantic * sem + lambda_lpips * lp
    return SsasLossBundle(main_loss=main, semantic=sem, lpips=lp, total=total)


__all__ = [
    "SsasLossBundle",
    "photo_loss",
    "semantic_token_mse",
    "ssas_total_loss",
]
