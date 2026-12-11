"""FSGR multi-loss components.

The total loss in the figure is::

    L_total = alpha * L1 + beta * L_perceptual_VGGT

We expose two helpers and one bundled aggregator:

* :func:`saliency_weighted_l1` -- per-pixel L1 with the saliency map as a soft
  weight, normalized to unit mean by default. Reduces to plain L1 when
  ``saliency`` is ``None`` or constant, so
  this is a strict superset of splatfacto's photometric term.
* :func:`perceptual_vggt` -- compares the rendered image's VGGT aggregator
  tokens to the cached GT-side tokens (cosine + L2).  Only the rendered side
  goes through VGGT each step; the GT side is precomputed.
* :func:`fsgr_total_loss` -- combines them with the configured ``alpha``,
  ``beta`` and returns a dict ready to merge into nerfstudio's loss_dict.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple

import torch
import torch.nn.functional as F


def saliency_weighted_l1(
    pred: torch.Tensor,
    gt: torch.Tensor,
    saliency: Optional[torch.Tensor] = None,
    *,
    weight_lambda: float = 1.0,
    normalize_weights: bool = True,
) -> torch.Tensor:
    """Saliency-weighted L1, with unit-mean weights by default.

    Set ``normalize_weights=False`` to reproduce the legacy loss scaling.

    Reduces to plain L1 when ``saliency is None`` or ``weight_lambda == 0``.

    Args:
        pred: ``(H, W, 3)`` rendered image (any dtype, will be cast to float).
        gt:   ``(H, W, 3)`` ground-truth image.
        saliency: ``(H, W)`` map in ``[0, 1]`` or ``None``.
        weight_lambda: how much to upweight high-saliency pixels.
    """
    if pred.shape != gt.shape:
        raise ValueError(f"pred {tuple(pred.shape)} != gt {tuple(gt.shape)}")
    diff = (pred.float() - gt.float()).abs()
    if saliency is None or weight_lambda == 0.0:
        return diff.mean()
    if saliency.shape != pred.shape[:2]:
        # Resize saliency to match pred resolution (e.g. when nerfstudio downscales).
        saliency = F.interpolate(
            saliency[None, None].float(),
            size=pred.shape[:2],
            mode="bilinear",
            align_corners=False,
        )[0, 0]
    weight = 1.0 + weight_lambda * saliency.clamp(0.0, 1.0)
    if normalize_weights:
        weight = weight / weight.mean().clamp_min(1e-8)
    weighted = diff * weight[..., None]
    return weighted.mean()


def _to_btoken(x: torch.Tensor) -> torch.Tensor:
    """Coerce ``(P, C)`` / ``(B, P, C)`` / ``(B, S, P, C)`` to ``(B, P, C)``."""
    if x.dim() == 2:
        return x.unsqueeze(0)
    if x.dim() == 3:
        return x
    if x.dim() == 4:
        b, s, p, c = x.shape
        return x.reshape(b * s, p, c)
    raise ValueError(f"perceptual tokens must be 2-/3-/4-d; got {tuple(x.shape)}")


def perceptual_vggt(
    pred_tokens: torch.Tensor,
    gt_tokens: torch.Tensor,
    *,
    cosine_weight: float = 1.0,
    l2_weight: float = 1.0,
    eps: float = 1e-8,
) -> torch.Tensor:
    """Mixed cosine + L2 distance between two patch-token tensors.

    Both inputs must have a trailing channel dim and a matching token count.
    ``pred_tokens`` typically comes from running frozen VGGT on the rendered
    image at the *current* training step, ``gt_tokens`` from the cached
    precomputed GT-side bundle.
    """
    p = _to_btoken(pred_tokens)
    g = _to_btoken(gt_tokens).to(p)
    if p.shape != g.shape:
        raise ValueError(f"perceptual tokens shape mismatch: pred {tuple(p.shape)} vs gt {tuple(g.shape)}")
    cos = 1.0 - F.cosine_similarity(p, g, dim=-1, eps=eps).mean()
    l2 = (p - g).pow(2).mean()
    return cosine_weight * cos + l2_weight * l2


@dataclass
class FsgrLossOutputs:
    main_loss: torch.Tensor
    perceptual: torch.Tensor
    total: torch.Tensor

    def as_dict(self) -> Dict[str, torch.Tensor]:
        return {
            "main_loss": self.main_loss,
            "perceptual_vggt": self.perceptual,
        }


def fsgr_total_loss(
    pred_img: torch.Tensor,
    gt_img: torch.Tensor,
    *,
    pred_tokens: Optional[torch.Tensor],
    gt_tokens: Optional[torch.Tensor],
    saliency: Optional[torch.Tensor] = None,
    alpha: float = 1.0,
    beta: float = 0.1,
    saliency_weighted: bool = True,
    saliency_l1_lambda: float = 1.0,
    normalize_saliency_weights: bool = True,
) -> FsgrLossOutputs:
    """Compute the figure's ``alpha * L1 + beta * L_perceptual_VGGT``.

    When either token tensor is ``None`` (e.g. cache miss), the perceptual
    term silently degenerates to zero so training keeps progressing.
    """
    if saliency_weighted:
        l1 = saliency_weighted_l1(
            pred_img, gt_img, saliency, weight_lambda=saliency_l1_lambda,
            normalize_weights=normalize_saliency_weights,
        )
    else:
        l1 = (pred_img.float() - gt_img.float()).abs().mean()

    if pred_tokens is None or gt_tokens is None:
        perceptual = pred_img.new_zeros(())
    else:
        perceptual = perceptual_vggt(pred_tokens, gt_tokens)

    main = alpha * l1
    perc = beta * perceptual
    return FsgrLossOutputs(main_loss=main, perceptual=perc, total=main + perc)


__all__ = [
    "FsgrLossOutputs",
    "fsgr_total_loss",
    "perceptual_vggt",
    "saliency_weighted_l1",
]
