"""SsasModelConfig extends SplatfactoModelConfig."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional, Type

from nerfstudio.models.splatfacto import SplatfactoModelConfig


@dataclass
class SsasModelConfig(SplatfactoModelConfig):
    _target: Type = field(default_factory=lambda: _resolve_ssas_model())

    latent_dim: int = 32
    semantic_dim: int = 32
    """Gaussian semantic channels (rasterized as min(semantic_dim, 3) per pass)."""

    raster_semantic_channels: int = 3
    """Channels passed to gsplat per semantic render pass."""

    enable_semantic_loss: bool = True
    lambda_semantic: float = 0.05
    lambda_lpips: float = 0.05
    feature_cache_dir: Optional[str] = None
    enable_lpips: bool = True
    use_affine_illumination: bool = True
    gamma_min: float = 0.5
    gamma_max: float = 2.0
    beta_max: float = 0.25


def _resolve_ssas_model():
    from .model import SsasModel

    return SsasModel


__all__ = ["SsasModelConfig"]
