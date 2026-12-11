"""Detached current-error/attention priorities for a controlled ADC experiment.

This is a spatial allocation rule, not another image loss. RGB mismatch is
pooled to a fixed coarse patch grid. Attention and mismatch are converted to
tie-aware percentile ranks; their product is ranked again so placement, rather
than the product's smaller numerical scale, is the main intervention. Exactly
zero-residual patches are suppressed in error-bearing modes. Thus the mean
priority can differ when exact-match/masked regions exist; equal Gaussian count
or equal growth volume is not guaranteed and must be measured.

The rank product is a declared experimental choice, not a probability of surface
correctness, an attention explanation, or evidence for an improvement.
"""
from __future__ import annotations

from typing import Any, Dict, Tuple, Union

import torch
import torch.nn.functional as F


def _midrank(values: torch.Tensor) -> torch.Tensor:
    """Equal values receive equal percentile midranks, including constant maps."""
    flat = values.flatten()
    _, inverse, counts = torch.unique(flat, sorted=True, return_inverse=True, return_counts=True)
    midpoints = (counts.cumsum(0).float() - .5 * counts.float()) / flat.numel()
    return midpoints[inverse].reshape(values.shape)


@torch.no_grad()
def attention_error_priority(
    attention_map: torch.Tensor,
    pred_rgb: torch.Tensor,
    gt_rgb: torch.Tensor,
    *,
    mode: str = "attention_error",
    patch_grid: Union[int, Tuple[int, int]] = (37, 37),
) -> Tuple[torch.Tensor, Dict[str, Any]]:
    """Return ``(priority[Hrender,Wrender], JSON-compatible diagnostics)``.

    Inputs are an Hcache,Wcache attention guide and two identically aligned
    Hrender,Wrender,3 RGB images. The caller must perform the renderer's native
    GT downscaling, background compositing and mask operations beforehand.

    Modes:
      ``attention_error``: rank(rank(attention) * rank(pooled RGB L1 error));
      ``error_only``: rank(pooled RGB L1 error);
      ``attention_only``: the existing guide resized to the rendering, without
      ranking it again or gating it by error (the static attention control).

    Error-bearing modes return zero for a perfect reconstruction, and suppress
    exactly zero-error coarse patches even when other patches have error. The
    selected coarse priority is bilinearly enlarged to the render size. Neighbor
    interpolation can spread positive priority across a coarse-cell boundary.
    All outputs are detached float32 on pred_rgb.device; no random operations
    or in-place input changes occur and no RGB-loss gradient is added.
    """
    if mode not in {"attention_error", "error_only", "attention_only"}:
        raise ValueError(f"Unknown attention priority mode: {mode}")
    if pred_rgb.ndim != 3 or pred_rgb.shape[-1] != 3 or tuple(gt_rgb.shape) != tuple(pred_rgb.shape):
        raise ValueError("Expected identically shaped H,W,3 predicted/reference RGB")
    if min(pred_rgb.shape[:2]) < 1:
        raise ValueError("RGB images must have positive height and width")
    if attention_map.ndim != 2 or min(attention_map.shape) < 1:
        raise ValueError("Expected a nonempty Hcache,Wcache attention map")
    if isinstance(patch_grid, int):
        patch_grid = (patch_grid, patch_grid)
    if len(patch_grid) != 2 or min(patch_grid) < 1 or any(int(v) != v for v in patch_grid):
        raise ValueError("patch_grid must contain two positive integers")
    pred = pred_rgb.detach().float()
    gt = gt_rgb.detach().to(device=pred.device, dtype=torch.float32)
    attention = attention_map.detach().to(device=pred.device, dtype=torch.float32)
    if not (torch.isfinite(pred).all() and torch.isfinite(gt).all() and torch.isfinite(attention).all()):
        raise ValueError("Attention priority inputs must be finite")
    if float(attention.min()) < -1e-6 or float(attention.max()) > 1 + 1e-6:
        raise ValueError("Attention guide must lie in [0,1]")
    attention = attention.clamp(0, 1)
    h, w = pred.shape[:2]
    coarse = (min(int(patch_grid[0]), h), min(int(patch_grid[1]), w))
    residual = (pred - gt).abs().mean(dim=-1)
    pooled = F.adaptive_avg_pool2d(residual[None, None], coarse)[0, 0]
    active = pooled > 0
    error_rank = _midrank(pooled)
    coarse_attention = F.interpolate(attention[None, None], size=coarse,
                                     mode="bilinear", align_corners=False)[0, 0]
    attention_rank = _midrank(coarse_attention)
    if mode == "attention_only":
        priority = F.interpolate(attention[None, None], size=(h, w),
                                 mode="bilinear", align_corners=False)[0, 0]
        coarse_priority = coarse_attention
    else:
        if mode == "error_only":
            coarse_priority = error_rank
        else:
            coarse_priority = _midrank(attention_rank * error_rank)
        # Relative ranking must not invent error priority on a perfect patch.
        coarse_priority = torch.where(active, coarse_priority, torch.zeros_like(coarse_priority))
        priority = F.interpolate(coarse_priority[None, None], size=(h, w),
                                 mode="bilinear", align_corners=False)[0, 0]
    priority = priority.clamp(0, 1).detach()
    diagnostics = {
        "mode": mode,
        "definition": "tie-aware attention/error rank product then rerank" if mode == "attention_error"
                      else "tie-aware current-error percentile" if mode == "error_only"
                      else "existing attention guide resized only",
        "render_shape": [h, w],
        "attention_shape": list(attention.shape),
        "coarse_grid": list(coarse),
        "rgb_error": "mean absolute channel error after caller compositing/masking",
        "error_mean": float(residual.mean()),
        "error_max": float(residual.max()),
        "pooled_error_mean": float(pooled.mean()),
        "pooled_error_max": float(pooled.max()),
        "zero_error_coarse_fraction": float((~active).float().mean()),
        "active_error_coarse_fraction": float(active.float().mean()),
        "perfect_reconstruction": not bool(active.any()),
        "attention_constant_on_grid": bool(coarse_attention.max() == coarse_attention.min()),
        "error_constant_on_grid": bool(pooled.max() == pooled.min()),
        "attention_rank_mean": float(attention_rank.mean()),
        "error_rank_mean": float(error_rank.mean()),
        "coarse_priority_mean": float(coarse_priority.mean()),
        "priority_mean": float(priority.mean()),
        "priority_std": float(priority.std(unbiased=False)),
        "priority_min": float(priority.min()),
        "priority_max": float(priority.max()),
        "priority_nonzero_fraction": float((priority > 0).float().mean()),
        "detached": not priority.requires_grad,
        "zero_error_patches_suppressed": mode != "attention_only",
        "attention_probability": False,
        "equal_gaussian_count_guaranteed": False,
    }
    return priority, diagnostics


__all__ = ["attention_error_priority"]
