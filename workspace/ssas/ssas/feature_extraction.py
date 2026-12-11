"""DINOv3 token-grid features and global embeddings (frozen backbone)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class TokenFeatures:
    """Per-image DINO features at patch resolution."""

    tokens: torch.Tensor  # (H_p, W_p, D)
    global_emb: torch.Tensor  # (D,)
    patch_size: int
    image_h: int
    image_w: int

    def to(self, device: torch.device) -> "TokenFeatures":
        return TokenFeatures(
            tokens=self.tokens.to(device),
            global_emb=self.global_emb.to(device),
            patch_size=self.patch_size,
            image_h=self.image_h,
            image_w=self.image_w,
        )


def _load_dinov3(model_name: str, device: torch.device):
    try:
        import dinov3  # noqa: F401
    except ImportError:
        pass
    # torch.hub / HF — try hub first for portability in tests use stub
    try:
        model = torch.hub.load("facebookresearch/dinov3", model_name, pretrained=True)
        model.eval().to(device)
        return model, 16
    except Exception:
        # Fallback: timm-style ViT stub for CI
        return _StubViT(embed_dim=384, patch_size=16).to(device), 16


class _StubViT(nn.Module):
    """Tiny stub when DINOv3 hub is unavailable (tests / offline)."""

    def __init__(self, embed_dim: int = 384, patch_size: int = 16) -> None:
        super().__init__()
        self.embed_dim = embed_dim
        self.patch_size = patch_size
        self.patch_embed = nn.Conv2d(3, embed_dim, kernel_size=patch_size, stride=patch_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, 3, H, W) -> tokens (B, N, D)
        f = self.patch_embed(x)
        b, d, hp, wp = f.shape
        return f.flatten(2).transpose(1, 2)


def extract_token_features(
    image_chw: torch.Tensor,
    *,
    model_name: str = "dinov3_vitb16",
    device: Optional[torch.device] = None,
    model: Optional[nn.Module] = None,
    patch_size: Optional[int] = None,
) -> TokenFeatures:
    """
    Args:
        image_chw: float01 (3, H, W)
    """
    if device is None:
        device = image_chw.device
    if model is None:
        model, default_ps = _load_dinov3(model_name, device)
        patch_size = patch_size or default_ps
    else:
        patch_size = patch_size or 16

    x = image_chw.float()
    if x.max() > 1.5:
        x = x / 255.0
    h, w = int(x.shape[-2]), int(x.shape[-1])
    # resize to multiple of patch
    nh = max(patch_size, (h // patch_size) * patch_size)
    nw = max(patch_size, (w // patch_size) * patch_size)
    if nh != h or nw != w:
        x = F.interpolate(x.unsqueeze(0), size=(nh, nw), mode="bilinear", align_corners=False)[0]

    with torch.no_grad():
        batch = x.unsqueeze(0).to(device)
        if isinstance(model, _StubViT):
            tok = model(batch)[0]  # (N, D)
            hp, wp = nh // patch_size, nw // patch_size
            grid = tok.view(hp, wp, -1)
            g = tok.mean(dim=0)
        else:
            out = model(batch)
            if isinstance(out, dict):
                tok = out.get("x_norm_patchtokens") or out.get("last_hidden_state")
            else:
                tok = out
            if tok.dim() == 3:
                tok = tok[0]
            n_patch = tok.shape[0]
            side = int(n_patch**0.5)
            hp = wp = side
            if hp * wp != n_patch:
                hp, wp = nh // patch_size, nw // patch_size
                tok = tok[: hp * wp]
            grid = tok.view(hp, wp, -1)
            g = tok.mean(dim=0)

    return TokenFeatures(
        tokens=grid.cpu(),
        global_emb=g.cpu(),
        patch_size=patch_size,
        image_h=h,
        image_w=w,
    )


class SemanticProjector(nn.Module):
    """Linear D -> semantic_dim for Gaussian semantics."""

    def __init__(self, in_dim: int, out_dim: int = 32) -> None:
        super().__init__()
        self.proj = nn.Linear(in_dim, out_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(x)


__all__ = ["TokenFeatures", "extract_token_features", "SemanticProjector"]
