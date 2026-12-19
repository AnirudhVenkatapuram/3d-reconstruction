"""Pool rendered semantic maps to DINOv3 token grid."""

from __future__ import annotations

import torch
import torch.nn.functional as F


def pool_to_token_grid(
    feat_hwc: torch.Tensor,
    h_p: int,
    w_p: int,
) -> torch.Tensor:
    """
    Args:
        feat_hwc: (H, W, C) rendered semantics
    Returns:
        (h_p, w_p, C) adaptive average pool
    """
    if feat_hwc.dim() != 3:
        raise ValueError(f"expected (H,W,C), got {tuple(feat_hwc.shape)}")
    chw = feat_hwc.permute(2, 0, 1).unsqueeze(0).float()
    pooled = F.adaptive_avg_pool2d(chw, (h_p, w_p))
    return pooled[0].permute(1, 2, 0)


__all__ = ["pool_to_token_grid"]
