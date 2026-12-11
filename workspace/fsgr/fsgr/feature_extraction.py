"""Turn VGGT aggregator outputs into the FSGR "Guide" tensors.

The figure splits the multi-scale features into:

  * Semantic features    -- late aggregator blocks
  * Structural features  -- early aggregator blocks
  * Saliency map         -- per-token activation magnitude, normalised to [0, 1]
  * Global attention map -- per-token attention magnitude across the layers,
                            normalised to [0, 1]

This module is pure ``torch`` (CPU OK) and depends *only* on tensor shapes from
:func:`fsgr.vggt_backbone.vggt_aggregate`, so it can be tested with a tiny
fake VGGT.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F


@dataclass
class GuideFeatures:
    """The FSGR "Guide" -- one bundle per input image.

    Shapes:
        semantic:  ``(H_p, W_p, C)``  float
        structural:``(H_p, W_p, C)``  float
        saliency:  ``(H, W)``         float in [0, 1]
        attention: ``(H, W)``         float in [0, 1]
        tokens:    ``(P_patch, C)``   semantic-layer patch tokens, used as the
                                       GT side of the perceptual loss.
    """

    semantic: torch.Tensor
    structural: torch.Tensor
    saliency: torch.Tensor
    attention: torch.Tensor
    tokens: torch.Tensor

    def to(self, device: torch.device) -> "GuideFeatures":
        return GuideFeatures(
            semantic=self.semantic.to(device),
            structural=self.structural.to(device),
            saliency=self.saliency.to(device),
            attention=self.attention.to(device),
            tokens=self.tokens.to(device),
        )


def _strip_special_tokens(tokens: torch.Tensor, patch_start_idx: int) -> torch.Tensor:
    """Drop the ``patch_start_idx`` camera+register tokens, keep patch tokens.

    Input ``tokens`` is ``(B, S, P, C)`` and we return ``(B, S, P_patch, C)``.
    """
    return tokens[..., patch_start_idx:, :]


def _resolve_layer_tokens(
    tokens_list: Sequence[Optional[torch.Tensor]],
    layer: int,
) -> Tuple[torch.Tensor, int]:
    """Pick a non-``None`` aggregator layer near ``layer``.

    Newer VGGT aggregators only materialise a sparse set of cached layers and
    leave the rest as ``None`` (stable indices).  Requested indices that land
    on a hole snap to the nearest cached tensor by absolute index distance
    (no wrap-around), breaking ties toward the earlier layer.
    """
    n = len(tokens_list)
    if n == 0:
        raise ValueError("tokens_list is empty")
    idx = layer % n
    if tokens_list[idx] is not None:
        return tokens_list[idx], idx  # type: ignore[return-value]
    best_i: Optional[int] = None
    best_dist: Optional[int] = None
    best_tok: Optional[torch.Tensor] = None
    for i, tok in enumerate(tokens_list):
        if tok is None:
            continue
        dist = abs(i - idx)
        if best_dist is None or dist < best_dist or (dist == best_dist and i < int(best_i)):
            best_i, best_dist, best_tok = i, dist, tok
    if best_tok is None or best_i is None:
        raise ValueError("tokens_list has no non-None layer tensors")
    return best_tok, best_i


def _patch_to_grid(patch_tokens: torch.Tensor, h_p: int, w_p: int) -> torch.Tensor:
    """``(B, S, H_p*W_p, C)`` -> ``(B, S, H_p, W_p, C)``."""
    b, s, p, c = patch_tokens.shape
    if p != h_p * w_p:
        raise ValueError(
            f"patch_tokens P={p} != H_p*W_p={h_p}*{w_p}={h_p*w_p}; "
            f"check image_size / patch_size alignment."
        )
    return patch_tokens.view(b, s, h_p, w_p, c)


def _normalise_unit(x: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """Min-max normalise to ``[0, 1]`` along the last 2 dims (H, W)."""
    flat = x.flatten(start_dim=-2)
    mn = flat.min(dim=-1, keepdim=True).values
    mx = flat.max(dim=-1, keepdim=True).values
    out = (flat - mn) / (mx - mn + eps)
    return out.view_as(x)


def _upsample_hw(grid: torch.Tensor, target_h: int, target_w: int) -> torch.Tensor:
    """Bilinear upsample a ``(..., H_p, W_p)`` map to ``(..., target_h, target_w)``."""
    orig_shape = grid.shape
    flat = grid.reshape(-1, 1, orig_shape[-2], orig_shape[-1])
    up = F.interpolate(flat, size=(target_h, target_w), mode="bilinear", align_corners=False)
    return up.reshape(*orig_shape[:-2], target_h, target_w)


def saliency_from_tokens(
    patch_tokens_grid: torch.Tensor,
    image_h: int,
    image_w: int,
) -> torch.Tensor:
    """Per-image saliency map ``(B, S, H, W)`` in ``[0, 1]``.

    Saliency = L2 norm of the deepest patch tokens, then min-max normalised
    per image and bilinearly upsampled to the input resolution.  This is a
    well-known proxy for "where the network is paying attention" without
    needing to crack open attention weights.
    """
    if patch_tokens_grid.dim() != 5:
        raise ValueError(f"expected (B,S,H_p,W_p,C); got {tuple(patch_tokens_grid.shape)}")
    mag = patch_tokens_grid.norm(dim=-1)  # (B, S, H_p, W_p)
    mag = _normalise_unit(mag)
    return _upsample_hw(mag, image_h, image_w).clamp(0.0, 1.0)


def attention_from_layers(
    tokens_per_layer: Sequence[torch.Tensor],
    patch_start_idx: int,
    h_p: int,
    w_p: int,
    image_h: int,
    image_w: int,
) -> torch.Tensor:
    """Global attention proxy = mean over layers of L2 norm of patch tokens.

    Returns ``(B, S, H, W)`` in [0, 1].  This corresponds to the
    "Global Attention Maps" output in the figure -- a coarse layer-averaged
    activation map that captures *what's structurally important* across the
    transformer stack.
    """
    if len(tokens_per_layer) == 0:
        raise ValueError("tokens_per_layer is empty")
    per_layer_norms = []
    for tok in tokens_per_layer:
        if tok is None:
            continue
        patch = _strip_special_tokens(tok, patch_start_idx)
        grid = _patch_to_grid(patch, h_p, w_p)
        per_layer_norms.append(grid.norm(dim=-1))  # (B, S, H_p, W_p)
    if not per_layer_norms:
        raise ValueError("tokens_per_layer has no non-None tensors")
    stacked = torch.stack(per_layer_norms, dim=0)  # (L, B, S, H_p, W_p)
    mean = stacked.mean(dim=0)
    mean = _normalise_unit(mean)
    return _upsample_hw(mean, image_h, image_w).clamp(0.0, 1.0)


def extract_guide_features(
    tokens_list: List[torch.Tensor],
    patch_start_idx: int,
    image_h: int,
    image_w: int,
    *,
    semantic_layer: int = -1,
    structural_layer: int = 0,
    patch_size: int = 14,
) -> List[List[GuideFeatures]]:
    """Per-image FSGR guide features.

    Args:
        tokens_list: VGGT aggregator output -- list of ``(B, S, P, C)`` tensors.
        patch_start_idx: index where patch tokens begin in P.
        image_h, image_w: spatial size of the input image fed to VGGT.
        semantic_layer: which aggregator block index supplies the "semantic" tokens.
        structural_layer: which aggregator block index supplies the "structural" tokens.
        patch_size: VGGT patch size (defaults 14).

    Returns:
        A nested list ``out[b][s]`` of :class:`GuideFeatures`.
    """
    if image_h % patch_size or image_w % patch_size:
        raise ValueError(
            f"image_h x image_w ({image_h}x{image_w}) must be divisible by patch_size ({patch_size})"
        )
    h_p = image_h // patch_size
    w_p = image_w // patch_size

    # Resolve negative indices; snap through VGGT sparse-cache holes (None).
    sem_tok, _sem_idx = _resolve_layer_tokens(tokens_list, semantic_layer)
    str_tok, _str_idx = _resolve_layer_tokens(tokens_list, structural_layer)

    sem_patch = _patch_to_grid(_strip_special_tokens(sem_tok, patch_start_idx), h_p, w_p)
    str_patch = _patch_to_grid(_strip_special_tokens(str_tok, patch_start_idx), h_p, w_p)

    saliency = saliency_from_tokens(sem_patch, image_h, image_w)
    attention = attention_from_layers(tokens_list, patch_start_idx, h_p, w_p, image_h, image_w)

    b, s, _, _, _ = sem_patch.shape
    out: List[List[GuideFeatures]] = []
    for bi in range(b):
        row: List[GuideFeatures] = []
        for si in range(s):
            row.append(
                GuideFeatures(
                    semantic=sem_patch[bi, si].detach().cpu(),
                    structural=str_patch[bi, si].detach().cpu(),
                    saliency=saliency[bi, si].detach().cpu(),
                    attention=attention[bi, si].detach().cpu(),
                    tokens=sem_patch[bi, si].detach().cpu().reshape(h_p * w_p, -1),
                )
            )
        out.append(row)
    return out


def select_perceptual_tokens(
    tokens_list: List[torch.Tensor],
    patch_start_idx: int,
    layer: int = -1,
) -> torch.Tensor:
    """``(B, S, P_patch, C)`` patch tokens from one aggregator block, for perceptual loss."""
    sel, _ = _resolve_layer_tokens(tokens_list, layer)
    return _strip_special_tokens(sel, patch_start_idx)


def sample_saliency_at_pixels(
    saliency_map: torch.Tensor,
    pixels_xy: torch.Tensor,
) -> torch.Tensor:
    """Bilinearly sample a ``(H, W)`` saliency map at ``(N, 2)`` pixel coords.

    ``pixels_xy[..., 0]`` is x in ``[0, W]``, ``pixels_xy[..., 1]`` is y in ``[0, H]``.
    Out-of-bounds samples return 0.
    """
    if saliency_map.dim() != 2:
        raise ValueError(f"saliency_map must be (H,W); got {tuple(saliency_map.shape)}")
    h, w = saliency_map.shape
    if pixels_xy.numel() == 0:
        return pixels_xy.new_zeros(pixels_xy.shape[:-1])

    x = pixels_xy[..., 0]
    y = pixels_xy[..., 1]
    in_bounds = (x >= 0) & (x <= w - 1) & (y >= 0) & (y <= h - 1)

    norm_x = (x.clamp(0, w - 1) / max(w - 1, 1)) * 2.0 - 1.0
    norm_y = (y.clamp(0, h - 1) / max(h - 1, 1)) * 2.0 - 1.0
    grid = torch.stack([norm_x, norm_y], dim=-1)  # (..., 2)

    flat = saliency_map[None, None]  # (1, 1, H, W)
    grid4 = grid.reshape(1, -1, 1, 2)
    sampled = F.grid_sample(flat, grid4, mode="bilinear", align_corners=True, padding_mode="zeros")
    sampled = sampled.reshape(grid.shape[:-1])
    return torch.where(in_bounds, sampled, torch.zeros_like(sampled))


__all__ = [
    "GuideFeatures",
    "extract_guide_features",
    "saliency_from_tokens",
    "attention_from_layers",
    "select_perceptual_tokens",
    "sample_saliency_at_pixels",
]
