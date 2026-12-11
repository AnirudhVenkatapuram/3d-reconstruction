"""gsplat ``DefaultStrategy`` driven by a per-Gaussian saliency accumulator.

This is the "Feature-Steered Adaptive Density Control" box in the figure --
the grow / split / cull thresholds are scaled by VGGT saliency at each
Gaussian's projected pixel.  Gaussians falling on salient pixels get a
*lower* gradient threshold and densify earlier; flat-background Gaussians
keep splatfacto's stock threshold.

Design:

* ``state["saliency_sum"]`` accumulates per-Gaussian saliency over visible
  splats (mirrors the ``state["count"]`` accumulator already in
  ``DefaultStrategy``).
* ``info["saliency_map"]`` (HxW float in [0, 1]) is what the model passes in
  for the current camera; we sample it at each Gaussian's projected pixel
  using the existing ``info["means2d"]``.
* ``_grow_gs`` is overridden to use ``modulated_threshold`` per Gaussian.

The actual *threshold modulation math* is exposed as a free function
:func:`modulated_grow_threshold` so it can be unit-tested without spinning up
the gsplat optimizer fixture.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple, Union

import torch

logger = logging.getLogger(__name__)


def modulated_grow_threshold(
    base_thresh: float,
    saliency_sum: torch.Tensor,
    count: torch.Tensor,
    *,
    saliency_lambda: float = 2.0,
) -> torch.Tensor:
    """Per-Gaussian densify-grad threshold = ``base / (1 + lambda * mean_saliency)``.

    Saliency is averaged per Gaussian across all visible frames.  When a
    Gaussian has never been visible (``count == 0``) we fall back to the base
    threshold (no modulation).
    """
    safe_count = count.clamp_min(1.0)
    mean_saliency = saliency_sum / safe_count
    mean_saliency = mean_saliency.clamp(0.0, 1.0)
    observed = count > 0
    if not bool(observed.any()):
        return torch.full_like(mean_saliency, base_thresh)
    # Center over observed Gaussians in the current refinement window.
    # Each observed Gaussian has equal weight, independent of its view count.
    center = mean_saliency[observed].mean()
    factor = 1.0 + saliency_lambda * (mean_saliency - center)
    if not bool(torch.isfinite(factor).all()) or bool((factor[observed] <= 0).any()):
        raise ValueError("centered priority multiplier must be positive and finite")
    thresh = base_thresh / factor
    return torch.where(observed, thresh, torch.full_like(thresh, base_thresh))


def sample_saliency_at_means2d(
    saliency_map: torch.Tensor,
    means2d_xy: torch.Tensor,
    width: int,
    height: int,
) -> torch.Tensor:
    """``means2d_xy`` is the gsplat ``info["means2d"]`` slice in pixel coords.

    Returns a per-Gaussian saliency sample in [0, 1].  Out-of-frame Gaussians
    sample 0.  Pure ``torch`` so it works on CPU.
    """
    if saliency_map.dim() != 2:
        raise ValueError(f"saliency_map must be (H,W); got {tuple(saliency_map.shape)}")
    if width <= 0 or height <= 0:
        raise ValueError("render width and height must be positive")

    if means2d_xy.numel() == 0:
        return means2d_xy.new_zeros(means2d_xy.shape[:-1])

    x = means2d_xy[..., 0]
    y = means2d_xy[..., 1]
    in_bounds = (x >= 0) & (x <= width - 1) & (y >= 0) & (y <= height - 1)
    # Render pixel centers -> normalized image coordinates. align_corners=False
    # uses the same half-pixel convention as the L1 saliency resize, including
    # when the feature cache and render have different aspect ratios/sizes.
    norm_x = 2.0 * (x + 0.5) / width - 1.0
    norm_y = 2.0 * (y + 0.5) / height - 1.0
    grid = torch.stack([norm_x, norm_y], dim=-1).reshape(1, -1, 1, 2)
    sampled = torch.nn.functional.grid_sample(
        saliency_map[None, None].to(device=grid.device, dtype=grid.dtype),
        grid,
        mode="bilinear",
        align_corners=False,
        padding_mode="border",
    )
    return torch.where(
        in_bounds.flatten().reshape(sampled.shape[:1] + sampled.shape[2:]),
        sampled.reshape(sampled.shape[:1] + sampled.shape[2:]),
        torch.zeros_like(sampled.reshape(sampled.shape[:1] + sampled.shape[2:])),
    ).reshape(means2d_xy.shape[:-1])


# We import gsplat lazily so importing this module on CPU/CI doesn't require
# gsplat to be installed.  All CPU tests use :func:`modulated_grow_threshold`
# directly.
def _import_default_strategy():
    from gsplat.strategy import DefaultStrategy  # type: ignore

    return DefaultStrategy


def make_feature_steered_strategy(**kwargs: Any):
    """Construct a ``FeatureSteeredStrategy`` (subclass of ``DefaultStrategy``)."""
    DefaultStrategy = _import_default_strategy()

    @dataclass
    class FeatureSteeredStrategy(DefaultStrategy):  # type: ignore[misc, valid-type]
        """``DefaultStrategy`` whose densify thresholds bend toward salient pixels."""

        saliency_lambda: float = 2.0
        max_gaussians: int = 0

        def initialize_state(self, scene_scale: float = 1.0) -> Dict[str, Any]:  # type: ignore[override]
            state = super().initialize_state(scene_scale=scene_scale)
            state["saliency_sum"] = None
            state["saliency_count"] = None
            return state

        def _update_state(  # type: ignore[override]
            self,
            params,
            state: Dict[str, Any],
            info: Dict[str, Any],
            packed: bool = False,
        ) -> None:
            super()._update_state(params, state, info, packed=packed)

            sal_map = info.get("saliency_map", None)
            means2d = info.get("means2d", None)
            n_gauss = len(list(params.values())[0])
            if state["saliency_sum"] is None:
                device = state["count"].device if state["count"] is not None else means2d.device
                state["saliency_sum"] = torch.zeros(n_gauss, device=device)
            if state.get("saliency_count") is None:
                state["saliency_count"] = torch.zeros_like(state["saliency_sum"])

            if sal_map is None or means2d is None:
                return

            # means2d is (C, N, 2) (unpacked) -- collapse over cameras like
            # DefaultStrategy does for grad accumulation.
            if packed:
                gs_ids = info["gaussian_ids"]
                xy = means2d
            else:
                radii = info["radii"]
                sel = radii > 0.0
                gs_ids = torch.where(sel)[1]
                xy = means2d[sel]

            if gs_ids.numel() == 0:
                return

            width = int(info["width"])
            height = int(info["height"])
            sampled = sample_saliency_at_means2d(sal_map.detach(), xy.detach(), width, height)
            state["saliency_sum"].index_add_(0, gs_ids, sampled.to(state["saliency_sum"]))
            state["saliency_count"].index_add_(0, gs_ids, torch.ones_like(sampled).to(state["saliency_count"]))

        @torch.no_grad()
        def _grow_gs(  # type: ignore[override]
            self,
            params,
            optimizers,
            state: Dict[str, Any],
            step: int,
        ) -> Tuple[int, int]:
            from gsplat.strategy.ops import duplicate, split  # type: ignore

            count = state["count"]
            grads = state["grad2d"] / count.clamp_min(1)
            saliency_sum = state.get("saliency_sum")
            if saliency_sum is None:
                saliency_sum = torch.zeros_like(grads)

            thresh_per_gaussian = modulated_grow_threshold(
                base_thresh=self.grow_grad2d,
                saliency_sum=saliency_sum,
                count=state.get("saliency_count") if state.get("saliency_count") is not None else count,
                saliency_lambda=self.saliency_lambda,
            )

            is_grad_high = grads > thresh_per_gaussian
            is_small = (
                torch.exp(params["scales"]).max(dim=-1).values
                <= self.grow_scale3d * state["scene_scale"]
            )
            is_dupli = is_grad_high & is_small

            is_large = ~is_small
            is_split = is_grad_high & is_large
            if step < self.refine_scale2d_stop_iter:
                is_split |= state["radii"] > self.grow_scale2d
            if self.max_gaussians > 0:
                from .residual_guidance import cap_growth_candidates

                # Screen-size splitting can also select a small Gaussian.
                # Give splitting precedence so every parent adds at most one.
                is_dupli &= ~is_split
                is_dupli, is_split = cap_growth_candidates(
                    is_dupli, is_split, grads / thresh_per_gaussian.clamp_min(1e-12),
                    self.max_gaussians - len(grads),
                )
            n_dupli = int(is_dupli.sum().item())
            n_split = int(is_split.sum().item())

            # gsplat.strategy.ops.{duplicate,split} iterate over ``state.items()``
            # and resize EVERY tensor they find (see lines 112-114, 170-174 of
            # gsplat/strategy/ops.py).  Our ``state["saliency_sum"]`` is in the
            # state dict, so gsplat keeps it aligned with the Gaussian count for
            # us -- we must NOT touch it ourselves or we'd double-resize.
            if n_dupli > 0:
                duplicate(params=params, optimizers=optimizers, state=state, mask=is_dupli)

            is_split = torch.cat(
                [is_split, torch.zeros(n_dupli, dtype=torch.bool, device=is_split.device)]
            )

            if n_split > 0:
                split(
                    params=params,
                    optimizers=optimizers,
                    state=state,
                    mask=is_split,
                    revised_opacity=self.revised_opacity,
                )

            return n_dupli, n_split

        def step_post_backward(  # type: ignore[override]
            self,
            params,
            optimizers,
            state: Dict[str, Any],
            step: int,
            info: Dict[str, Any],
            packed: bool = False,
        ) -> None:
            super().step_post_backward(
                params=params, optimizers=optimizers, state=state,
                step=step, info=info, packed=packed,
            )
            # Parent zeros ``state["grad2d"]`` and ``state["count"]`` at the end
            # of every refinement step.  Mirror that on our saliency accumulator
            # so ``mean_saliency = saliency_sum / count`` stays well-defined.
            if (
                step >= self.refine_stop_iter
                or step <= self.refine_start_iter
                or step % self.refine_every != 0
                or step % self.reset_every < self.pause_refine_after_reset
            ):
                return
            sal = state.get("saliency_sum")
            if isinstance(sal, torch.Tensor):
                sal.zero_()
            if isinstance(state.get("saliency_count"), torch.Tensor):
                state["saliency_count"].zero_()

    return FeatureSteeredStrategy(**kwargs)


__all__ = [
    "modulated_grow_threshold",
    "sample_saliency_at_means2d",
    "make_feature_steered_strategy",
]
