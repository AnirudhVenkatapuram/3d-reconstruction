"""Frozen VGGT backbone used as the FSGR "Guide".

We deliberately keep this module thin and side-effect-free at import time so
that pytest can import :mod:`fsgr` without VGGT being importable.  All heavy
work happens inside :func:`load_frozen_vggt` / :func:`vggt_aggregate`.
"""

from __future__ import annotations

import logging
import os
import sys
from pathlib import Path
from typing import Any, List, Optional, Tuple

import torch

logger = logging.getLogger(__name__)


def _default_vggt_path() -> Path:
    user = os.environ.get("USER") or os.environ.get("LOGNAME") or "user"
    return Path(f"/scratch/{user}/vggt")


def ensure_vggt_importable(vggt_path: Optional[os.PathLike] = None) -> None:
    """Add ``vggt_path`` to ``sys.path`` if ``vggt`` isn't already importable.

    The VGGT repo is a plain checkout under ``/scratch/$USER/vggt`` for us;
    nothing is pip-installed.  Calling this function is idempotent.
    """
    try:
        import vggt  # noqa: F401

        return
    except ImportError:
        pass

    candidate = Path(vggt_path) if vggt_path is not None else _default_vggt_path()
    if not candidate.exists():
        raise FileNotFoundError(
            f"VGGT path not found: {candidate}.  Set $FSGR_VGGT_PATH or pass "
            f"vggt_path= to ensure_vggt_importable()."
        )
    sys.path.insert(0, str(candidate))
    import vggt  # noqa: F401  -- final sanity check


def load_frozen_vggt(
    checkpoint: str = "facebook/VGGT-1B",
    *,
    device: Optional[torch.device] = None,
    dtype: torch.dtype = torch.float32,
    vggt_path: Optional[os.PathLike] = None,
    img_size: int = 518,
    patch_size: int = 14,
    embed_dim: int = 1024,
) -> torch.nn.Module:
    """Load VGGT, set ``eval()``, freeze all parameters, return the module.

    ``checkpoint`` may be a Hugging Face hub id (e.g. ``facebook/VGGT-1B``) or a
    local ``.pt`` path.  We never train VGGT, so we always set ``requires_grad=False``.
    """
    ensure_vggt_importable(vggt_path)
    from vggt.models.vggt import VGGT  # noqa: WPS433

    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # A failed hub load must never silently return random frozen features.
    try:
        model = VGGT.from_pretrained(checkpoint)
    except Exception as exc:
        ckpt_path = Path(checkpoint)
        if not ckpt_path.is_file():
            raise RuntimeError(f"Could not load pretrained VGGT weights: {checkpoint}") from exc
        model = VGGT(img_size=img_size, patch_size=patch_size, embed_dim=embed_dim)
        state = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        if isinstance(state, dict) and "model" in state:
            state = state["model"]
        model.load_state_dict(state, strict=True)

    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    model.to(device=device, dtype=dtype)
    return model


def vggt_aggregate(
    model: torch.nn.Module,
    images: torch.Tensor,
    *,
    checkpoint_forward: bool = False,
) -> Tuple[List[torch.Tensor], int]:
    """Run the frozen aggregator while preserving derivatives to input images.

    Callers doing GT precomputation should supply their own ``torch.no_grad``
    context. Optional activation checkpointing limits render-side memory use
    without putting the frozen guide into training mode.

    Args:
        model: a frozen VGGT module from :func:`load_frozen_vggt`.
        images: ``(B, S, 3, H, W)`` or ``(S, 3, H, W)`` floats in [0, 1].

    Returns:
        tokens_list: list of ``(B, S, P, 2C)`` tensors -- one per attention block group.
                     P = ``patch_start_idx + (H/patch) * (W/patch)``.
        patch_start_idx: index in P at which patch tokens (vs camera/register tokens) begin.
    """
    if images.dim() == 4:
        images = images.unsqueeze(0)
    elif images.dim() != 5:
        raise ValueError(f"images must be (B,S,3,H,W) or (S,3,H,W); got {tuple(images.shape)}")

    aggregator = getattr(model, "aggregator", None)
    if aggregator is None:
        raise AttributeError("VGGT model has no .aggregator -- is this really a VGGT instance?")

    if checkpoint_forward and torch.is_grad_enabled() and images.requires_grad:
        from torch.utils.checkpoint import checkpoint

        tokens_list, patch_start_idx = checkpoint(aggregator, images, use_reentrant=False)
    else:
        tokens_list, patch_start_idx = aggregator(images)
    return tokens_list, patch_start_idx


def vggt_patch_grid_shape(image_h: int, image_w: int, patch_size: int = 14) -> Tuple[int, int]:
    """``(H_p, W_p)`` -- patch-token grid for an HxW input."""
    if image_h % patch_size or image_w % patch_size:
        raise ValueError(
            f"image size ({image_h}x{image_w}) must be divisible by patch_size ({patch_size}); "
            f"resize/pad before passing to VGGT."
        )
    return image_h // patch_size, image_w // patch_size


__all__ = [
    "ensure_vggt_importable",
    "load_frozen_vggt",
    "vggt_aggregate",
    "vggt_patch_grid_shape",
]
