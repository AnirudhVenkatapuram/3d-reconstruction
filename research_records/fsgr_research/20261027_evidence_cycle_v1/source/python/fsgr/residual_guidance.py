"""Experimental error-driven guidance; no learned attention or confidence claim.

The map measures current reconstruction disagreement, not feature magnitude.
The RGB-gradient budget is a local stability heuristic, not a guarantee about
Gaussian parameter gradients, Adam updates, or other camera views.
"""
from __future__ import annotations

import math
from typing import Sequence, Tuple

import torch
import torch.nn.functional as F


def guidance_schedule(step: int, warmup: int, ramp: int) -> float:
    if warmup < 0 or ramp < 0:
        raise ValueError("warmup and ramp must be nonnegative")
    if step < warmup:
        return 0.0
    return 1.0 if ramp == 0 else min(1.0, (step - warmup) / ramp)


def normalized_feature_error(
    predicted: Sequence[torch.Tensor], reference: Sequence[torch.Tensor],
    grid: Tuple[int, int], image_size: Tuple[int, int],
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Equal-layer cosine loss and detached, spatial feature-error map.

    Inputs are patch-only tokens from matched, single-image guide forwards.
    Layers share a patch grid; this is multi-layer supervision, not a pyramid.
    Normalizing each token removes arbitrary activation-magnitude scaling.
    """
    if not predicted or len(predicted) != len(reference):
        raise ValueError("Matched, nonempty feature layer lists are required")
    errors = []
    for pred, target in zip(predicted, reference):
        if pred.shape != target.shape or pred.numel() != grid[0] * grid[1] * pred.shape[-1]:
            raise ValueError("Expected matching single-image patch tokens and grid")
        p = F.normalize(pred.float(), dim=-1, eps=1e-8)
        g = F.normalize(target.detach().to(pred).float(), dim=-1, eps=1e-8)
        # Half squared chord distance equals 1-cosine for nonzero tokens;
        # unlike 1-cosine it is exactly zero for identical zero tokens too.
        errors.append(0.5 * (p - g).square().sum(dim=-1).reshape(grid))
    error = torch.stack(errors).mean(dim=0)
    spatial = F.interpolate(error.detach()[None, None], size=image_size,
                            mode="bilinear", align_corners=False)[0, 0]
    return error.mean(), spatial


@torch.no_grad()
def residual_priority(
    feature_error: torch.Tensor, predicted_rgb: torch.Tensor, reference_rgb: torch.Tensor,
    *, rgb_scale: float = 0.05, feature_scale: float = 0.1,
) -> torch.Tensor:
    """Bounded priority requiring both RGB and feature disagreement.

    Absolute saturating scales avoid promoting numerical noise with per-image
    min/max normalization. High priority is NOT evidence of a static surface:
    occlusions, pose error and moving objects can also cause disagreement.
    """
    if not all(math.isfinite(v) and v > 0 for v in (rgb_scale, feature_scale)):
        raise ValueError("Residual scales must be finite and positive")
    if predicted_rgb.shape != reference_rgb.shape or feature_error.shape != predicted_rgb.shape[:2]:
        raise ValueError("Residual maps must match the rendered image")
    rgb = (predicted_rgb.float() - reference_rgb.float()).abs().mean(dim=-1)
    feature = feature_error.float().clamp_min(0)
    return (rgb / (rgb + rgb_scale)) * (feature / (feature + feature_scale))


def budget_feature_gradient(
    photo_loss: torch.Tensor, feature_loss: torch.Tensor, rgb: torch.Tensor, ratio: float,
) -> Tuple[torch.Tensor, dict]:
    """Cap the auxiliary RGB-gradient L2 norm; never amplify a weak signal.

    A detached first-order surrogate avoids a second VGGT backward. Its value
    equals the scaled feature loss and its RGB derivative equals the capped
    derivative. This intentionally does not support higher-order derivatives.
    autograd.grad stops at RGB, preserving rasterizer ADC gradient buffers.
    """
    if not math.isfinite(ratio) or ratio < 0:
        raise ValueError("Gradient ratio must be finite and nonnegative")
    photo_grad = torch.autograd.grad(photo_loss, rgb, retain_graph=True)[0].detach()
    feature_grad = torch.autograd.grad(feature_loss, rgb)[0].detach()
    photo_norm = photo_grad.float().norm()
    feature_norm = feature_grad.float().norm()
    if not torch.isfinite(photo_norm) or not torch.isfinite(feature_norm):
        raise FloatingPointError("Nonfinite guidance gradient")
    scale = (ratio * photo_norm / feature_norm.clamp_min(1e-12)).clamp(max=1.0)
    capped = feature_grad * scale.to(feature_grad)
    surrogate = feature_loss.detach() * scale + ((rgb - rgb.detach()) * capped).sum()
    diagnostics = {"feature_gradient_scale": scale,
                   "photo_rgb_gradient_norm": photo_norm,
                   "feature_rgb_gradient_norm": feature_norm,
                   "capped_feature_rgb_gradient_norm": capped.float().norm(),
                   "feature_photo_gradient_cosine": (
                       (photo_grad.float() * feature_grad.float()).sum()
                       / (photo_norm * feature_norm).clamp_min(1e-12)
                   )}
    return surrogate, diagnostics


def cap_growth_candidates(
    duplicate: torch.Tensor, split: torch.Tensor, priority: torch.Tensor, slots: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Select at most slots net-new primitives across clone/split candidates.

    gsplat duplicate adds one primitive and split replaces one with two.
    """
    if duplicate.shape != split.shape or priority.shape != split.shape:
        raise ValueError("Growth masks and scores must have matching shapes")
    if torch.any(duplicate & split):
        raise ValueError("A Gaussian cannot be both duplicated and split")
    candidates = torch.where(duplicate | split)[0]
    keep = torch.zeros_like(split)
    if slots > 0 and candidates.numel():
        chosen = candidates[torch.topk(priority[candidates], min(slots, candidates.numel())).indices]
        keep[chosen] = True
    return duplicate & keep, split & keep
