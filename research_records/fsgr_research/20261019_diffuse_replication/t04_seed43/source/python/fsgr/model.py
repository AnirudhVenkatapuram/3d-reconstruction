"""``FsgrModel`` -- Splatfacto with VGGT-steered ADC and a multi-loss head.

This file imports nerfstudio + gsplat and is therefore only usable in the
``ns2`` env on a GPU box.  CPU pytests do *not* import this module; they go
through :mod:`fsgr.losses` / :mod:`fsgr.feature_steered_strategy` directly.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import torch
from nerfstudio.models.splatfacto import SplatfactoModel

from nerfstudio.engine.callbacks import (
    TrainingCallback,
    TrainingCallbackAttributes,
    TrainingCallbackLocation,
)

from .config import FsgrModelConfig
from .feature_cache import FeatureCache
from .feature_extraction import select_perceptual_tokens
from .feature_steered_strategy import make_feature_steered_strategy
from .losses import fsgr_total_loss
from .vggt_backbone import ensure_vggt_importable, load_frozen_vggt, vggt_aggregate

logger = logging.getLogger(__name__)


def _resolve_idx(batch: Optional[Dict[str, Any]], camera) -> Optional[int]:
    """Pull the dataset index from either the batch or ``camera.metadata``."""
    if batch is not None:
        for key in ("image_idx", "camera_idx"):
            v = batch.get(key)
            if v is not None:
                try:
                    return int(v)
                except Exception:  # noqa: BLE001
                    pass
    meta = getattr(camera, "metadata", None) if camera is not None else None
    if isinstance(meta, dict) and "cam_idx" in meta:
        try:
            return int(meta["cam_idx"])
        except Exception:  # noqa: BLE001
            pass
    return None


class FsgrModel(SplatfactoModel):
    """Splatfacto + VGGT-steered ADC + multi-loss (L1 + perceptual VGGT)."""

    config: FsgrModelConfig

    # ----- module setup -----

    def populate_modules(self) -> None:  # type: ignore[override]
        super().populate_modules()
        # Replace splatfacto's DefaultStrategy with our feature-steered version.
        self.strategy = make_feature_steered_strategy(
            prune_opa=self.config.cull_alpha_thresh,
            grow_grad2d=self.config.densify_grad_thresh,
            grow_scale3d=self.config.densify_size_thresh,
            grow_scale2d=self.config.split_screen_size,
            prune_scale3d=self.config.cull_scale_thresh,
            prune_scale2d=self.config.cull_screen_size,
            refine_scale2d_stop_iter=self.config.stop_screen_size_at,
            refine_start_iter=self.config.warmup_length,
            refine_stop_iter=self.config.stop_split_at,
            reset_every=self.config.reset_alpha_every * self.config.refine_every,
            refine_every=self.config.refine_every,
            pause_refine_after_reset=self.num_train_data + self.config.refine_every,
            absgrad=self.config.use_absgrad,
            revised_opacity=False,
            verbose=True,
            saliency_lambda=self.config.densify_saliency_lambda,
        )
        self.strategy_state = self.strategy.initialize_state(scene_scale=1.0)

        self._feature_cache: Optional[FeatureCache] = None
        if self.config.feature_cache_dir:
            cache_path = Path(self.config.feature_cache_dir)
            if cache_path.is_dir():
                try:
                    self._feature_cache = FeatureCache(cache_path)
                    logger.info("FSGR: loaded feature cache (%d entries) from %s",
                                len(self._feature_cache), cache_path)
                    # Reconcile perceptual_render_size with the cache so token
                    # grids match -- the cosine/L2 perceptual loss requires
                    # rendered and cached tokens to share shape.
                    entries = list(self._feature_cache.entries())
                    if entries:
                        cached_size = int(entries[0].image_h)
                        if cached_size != self.config.perceptual_render_size:
                            logger.info(
                                "FSGR: overriding perceptual_render_size %d -> %d to match cache",
                                self.config.perceptual_render_size, cached_size,
                            )
                            self.config.perceptual_render_size = cached_size
                except Exception as exc:
                    raise RuntimeError(f"FSGR: failed to load feature cache {cache_path}") from exc
            else:
                raise FileNotFoundError(f"FSGR: feature_cache_dir {cache_path} does not exist")

        self._vggt: Optional[torch.nn.Module] = None  # lazy
        self._idx_to_stem: Dict[int, str] = {}        # populated in get_training_callbacks
        self._last_guide = None
        self._last_stem: Optional[str] = None

    # ----- training callback override: build idx->stem map once -----

    def step_post_backward(self, step):
        # Nerfstudio invokes this callback AFTER optimizer updates and gradient
        # logging (Trainer.train_iteration). Gaussian gradients are no longer
        # needed, while gsplat's split/duplicate temporarily copies large
        # parameter and Adam tensors. Keep projected means gradients intact:
        # those separate rasterizer tensors drive adaptive density control.
        for parameter in self.gauss_params.values():
            parameter.grad = None
        super().step_post_backward(step)

    def get_training_callbacks(  # type: ignore[override]
        self, training_callback_attributes: TrainingCallbackAttributes,
    ):
        cbs = super().get_training_callbacks(training_callback_attributes)
        # Build the map from the train dataset's image_filenames -- the only
        # place where ``cam_idx`` -> actual stem can be resolved.
        try:
            pipeline = training_callback_attributes.pipeline
            train_ds = pipeline.datamanager.train_dataset  # type: ignore[union-attr]
            image_filenames = list(train_ds.image_filenames)
            self._idx_to_stem = {i: Path(str(p)).stem for i, p in enumerate(image_filenames)}
            n_in_cache = (
                sum(1 for s in self._idx_to_stem.values() if self._feature_cache is not None and s in self._feature_cache)
                if self._feature_cache is not None else 0
            )
            logger.info(
                "FSGR: built idx->stem map for %d train cameras; %d match the feature cache",
                len(self._idx_to_stem), n_in_cache,
            )
        except Exception as exc:  # pragma: no cover -- diagnostic only
            logger.warning("FSGR: could not build idx->stem map (%s); cache lookup will fall back to cam_<idx>", exc)
        return cbs

    # ----- VGGT lazy loader -----

    def _maybe_load_vggt(self) -> Optional[torch.nn.Module]:
        if not self.config.enable_perceptual_loss:
            return None
        if self._vggt is not None:
            # pipeline.train() also visits registered children. The guide must
            # stay in eval mode even though gradients flow to its input image.
            return self._vggt.eval()
        with torch.random.fork_rng(devices=[]):
            # Lazy guide construction must not perturb the training CPU RNG.
            ensure_vggt_importable(self.config.vggt_path)
            self._vggt = load_frozen_vggt(
                self.config.vggt_checkpoint,
                device=self.device,
                vggt_path=self.config.vggt_path,
            )
        return self._vggt

    # ----- saliency feed-through -----

    def _lookup_guide(self, idx: Optional[int]):
        """Resolve a dataset index to a cached :class:`GuideFeatures` (or None)."""
        if idx is None or self._feature_cache is None:
            return None, None
        stem = self._idx_to_stem.get(idx)
        if stem is None or stem not in self._feature_cache:
            return None, stem
        try:
            guide = self._feature_cache.load(stem, device=self.device)
        except Exception as exc:  # pragma: no cover
            logger.warning("FSGR: cache load failed for stem=%s (%s)", stem, exc)
            return None, stem
        return guide, stem

    def get_outputs(self, camera) -> Dict[str, Any]:  # type: ignore[override]
        outputs = super().get_outputs(camera)
        if self.training and self._feature_cache is not None and getattr(self, "info", None) is not None:
            idx = _resolve_idx(None, camera)
            guide, stem = self._lookup_guide(idx)
            if guide is not None:
                self.info["saliency_map"] = guide.saliency
                self._last_guide = guide
                self._last_stem = stem
            else:
                self._last_guide = None
                self._last_stem = stem
        return outputs

    # ----- losses -----

    def get_loss_dict(self, outputs, batch, metrics_dict=None) -> Dict[str, torch.Tensor]:  # type: ignore[override]
        gt_img = self.composite_with_background(self.get_gt_img(batch["image"]), outputs["background"])
        pred_img = outputs["rgb"]

        if "mask" in batch:
            mask = self._downscale_if_required(batch["mask"]).to(self.device)
            assert mask.shape[:2] == gt_img.shape[:2] == pred_img.shape[:2]
            gt_img = gt_img * mask
            pred_img = pred_img * mask

        guide = self._last_guide
        if guide is None:
            idx = _resolve_idx(batch, None)
            guide, _ = self._lookup_guide(idx)

        saliency = guide.saliency if guide is not None else None
        gt_tokens = guide.tokens if guide is not None else None

        pred_tokens = None
        if (
            self.config.enable_perceptual_loss
            and self.config.beta > 0
            and gt_tokens is not None
            and (self.step % max(1, self.config.perceptual_every_n_steps) == 0)
        ):
            if self.config.perceptual_target_source == "matched_gt":
                # Cached original-image/Lanczos features need not equal the
                # features of the downsampled/masked training GT. Use exactly
                # the rendered branch's preprocessing and frozen guide.
                # Do not memoize by frame: resolution, masks and composited
                # backgrounds can change during training.
                with torch.no_grad():
                    gt_tokens = self._render_perceptual_tokens(gt_img.detach())
            elif self.config.perceptual_target_source != "cached":
                raise ValueError(f"Unknown perceptual target source: {self.config.perceptual_target_source}")
            pred_tokens = self._render_perceptual_tokens(pred_img)

        out = fsgr_total_loss(
            pred_img=pred_img,
            gt_img=gt_img,
            pred_tokens=pred_tokens,
            gt_tokens=gt_tokens,
            saliency=saliency,
            alpha=self.config.alpha,
            beta=self.config.beta,
            saliency_weighted=self.config.saliency_weighted_l1,
            saliency_l1_lambda=self.config.saliency_l1_lambda,
            normalize_saliency_weights=self.config.normalize_saliency_weights,
        )

        # Keep splatfacto's SSIM + scale_reg behaviour so visual quality stays
        # comparable to the baseline.
        simloss = 1 - self.ssim(
            pred_img.permute(2, 0, 1)[None, ...],
            gt_img.permute(2, 0, 1)[None, ...],
        )
        if self.config.use_scale_regularization and self.step % 10 == 0:
            scale_exp = torch.exp(self.scales)
            scale_reg = (
                torch.maximum(
                    scale_exp.amax(dim=-1) / scale_exp.amin(dim=-1),
                    torch.tensor(self.config.max_gauss_ratio),
                )
                - self.config.max_gauss_ratio
            )
            scale_reg = 0.1 * scale_reg.mean()
        else:
            scale_reg = torch.tensor(0.0).to(self.device)

        loss_dict: Dict[str, torch.Tensor] = {
            "main_loss": (1 - self.config.ssim_lambda) * out.main_loss + self.config.ssim_lambda * simloss,
            "perceptual_vggt": out.perceptual,
            "scale_reg": scale_reg,
        }

        if self.training:
            self.camera_optimizer.get_loss_dict(loss_dict)
            if self.config.use_bilateral_grid:
                from nerfstudio.model_components.lib_bilagrid import total_variation_loss

                loss_dict["tv_loss"] = 10 * total_variation_loss(self.bil_grids.grids)

        return loss_dict

    # ----- helpers -----

    def _render_perceptual_tokens(self, pred_img: torch.Tensor) -> Optional[torch.Tensor]:
        """Run frozen VGGT on the rendered image, return aggregator tokens."""
        vggt = self._maybe_load_vggt()
        if vggt is None:
            return None
        size = int(self.config.perceptual_render_size)
        chw = pred_img.permute(2, 0, 1)[None]  # (1, 3, H, W)
        chw = torch.nn.functional.interpolate(chw, size=(size, size), mode="bilinear", align_corners=False)
        chw = chw.unsqueeze(0)  # (B=1, S=1, 3, H, W)
        tokens_list, patch_start_idx = vggt_aggregate(
            vggt, chw, checkpoint_forward=self.config.perceptual_gradient_checkpointing,
        )
        tokens = select_perceptual_tokens(tokens_list, patch_start_idx, self.config.perceptual_token_layer)
        if torch.is_grad_enabled() and pred_img.requires_grad and not tokens.requires_grad:
            raise RuntimeError("FSGR perceptual tokens are detached from rendered RGB")
        return tokens


__all__ = ["FsgrModel"]
