"""Dataclass configs for the FSGR Nerfstudio plugin.

The model dataclass extends ``SplatfactoModelConfig`` so all stock splatfacto
knobs remain available -- we only *add* fields, never remove.

Importing this module DOES require nerfstudio (it inherits a nerfstudio
dataclass).  CPU-only tests should not import :mod:`fsgr.config` directly;
they exercise the lower-level helpers in :mod:`fsgr.losses`,
:mod:`fsgr.feature_extraction`, etc.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal, Optional, Tuple, Type

from nerfstudio.models.splatfacto import SplatfactoModelConfig


@dataclass
class FsgrModelConfig(SplatfactoModelConfig):
    """Feature-Steered Gaussian Refinement model config."""

    _target: Type = field(default_factory=lambda: _resolve_fsgr_model())

    alpha: float = 1.0
    """Weight on the photometric (L1 / saliency-weighted L1) term."""

    beta: float = 0.1
    """Weight on the VGGT perceptual term."""

    saliency_weighted_l1: bool = True
    """If True, replace splatfacto's plain L1 with the saliency-weighted variant."""

    saliency_l1_lambda: float = 1.0
    """``|pred - gt| * (1 + saliency_l1_lambda * saliency)``."""

    normalize_saliency_weights: bool = True
    """Normalize L1 saliency weights to unit mean; False reproduces legacy scaling."""

    densify_saliency_lambda: float = 2.0
    """Strategy lambda: per-Gaussian densify threshold = base / (1 + lambda * mean_saliency)."""

    perceptual_token_layer: int = -1
    """Which aggregator block index to compare for perceptual loss (``-1`` = last)."""

    perceptual_render_size: int = 518
    """Side length the rendered image is resized to before the per-step VGGT forward.
    Must match the size used at precompute time so token counts (and therefore
    cosine/L2 distances) line up.  Default matches VGGT-1B's native 518x518."""

    perceptual_every_n_steps: int = 1
    """Run the VGGT perceptual loss every N training steps (1 = always on).
    Bump this to e.g. 10 if VGGT forward dominates step time."""

    perceptual_gradient_checkpointing: bool = True
    """Recompute frozen-guide activations during backward to reduce GPU memory."""

    perceptual_target_source: Literal["matched_gt", "cached"] = "matched_gt"
    """Use the actual training GT through the same resize/guide path as RGB.
    ``cached`` reproduces historical targets extracted with different image
    preprocessing. Matched targets require an extra no-grad guide forward.
    """

    feature_cache_dir: Optional[str] = None
    """Path to an FSGR feature cache (precomputed via ``python -m fsgr.precompute_features``).

    If ``None``, FSGR falls back to splatfacto behaviour: no perceptual loss,
    no saliency steering -- matches the baseline so we can run quick smoke
    tests with ``ns-train fsgr`` even when no cache is available.
    """

    vggt_checkpoint: str = "facebook/VGGT-1B"
    """Hugging Face hub id or local ``.pt`` path."""

    vggt_path: Optional[str] = None
    """Optional path to add to ``sys.path`` so ``import vggt`` works."""

    enable_perceptual_loss: bool = True
    """If False, the VGGT-based perceptual loss is skipped (useful for ablations)."""

    guidance_mode: Literal["activation", "residual", "depth", "free_space"] = "activation"
    """Experimental residual mode uses current render/GT feature disagreement.
    Historical activation mode remains available for reproducible ablations.
    Residual mode requires matched_gt targets; no offline cache is needed.
    Depth mode is a separate experimental geometric-prior control.
    """

    residual_token_layers: Tuple[int, ...] = (0, -1)
    """Indices into materialized aggregator outputs; not spatial scales.
    (0,-1) selects earliest/latest available tensors, skipping None entries.
    """

    guidance_warmup_steps: int = 3000
    guidance_ramp_steps: int = 1000
    """Absolute training-step schedule for residual-mode guidance."""

    feature_gradient_ratio: float = 0.1
    """Residual-mode auxiliary RGB-gradient norm cap relative to L1+SSIM.
    A stability heuristic; does not bound Gaussian-space updates.
    """

    residual_rgb_scale: float = 0.05
    residual_feature_scale: float = 0.1
    """Absolute saturation scales for the RGB/feature disagreement product."""

    max_gaussians: int = 0
    """Growth ceiling (0 disables); does not prune an oversized initialization."""

    geometry_cache_dir: Optional[str] = None
    depth_loss_weight: float = .01
    depth_warmup_steps: int = 1000
    depth_ramp_steps: int = 1000
    depth_patch_size: int = 32
    depth_gradient_mode: Literal["coupled", "separate_all", "separate_shape_frozen"] = "coupled"
    """Separate depth renders isolate depth gradients from RGB density statistics."""
    free_space_weight: float = .001
    free_space_samples: int = 16
    free_space_maximum_fraction: float = .25
    free_space_warmup_steps: int = 1000
    free_space_ramp_steps: int = 1000
    free_space_freeze_shape: bool = True
    """Experimental observed-ray opacity-density prior, not FreeNeRF reproduction."""
    """Confidence-masked expected-depth control; not full VGGS or DNGaussian."""

    reconstruction_objective: Literal["stock", "wd_r"] = "stock"
    """Optional published WD-R comparator; requires the upstream WD package."""

    wd_sigma: float = 4.0
    wd_gamma: float = 0.028
    wd_original_weight: float = 1.0 / 0.09
    wd_warmup_steps: int = 3000
    """Paper settings, with outdoor gamma; not tuned on WRIVA."""


def _resolve_fsgr_model():
    # Defer the import so this dataclass module remains lightweight.
    from .model import FsgrModel

    return FsgrModel


__all__ = ["FsgrModelConfig"]
