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
from .feature_cache import FeatureCache, SaliencyGuide
from .feature_extraction import select_perceptual_tokens
from .feature_steered_strategy import make_feature_steered_strategy
from .losses import fsgr_total_loss
from .residual_guidance import (
    budget_feature_gradient, guidance_schedule, normalized_feature_error, residual_priority,
)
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
        # Keep the native strategy and lifecycle exactly when no feature
        # allocation or experimental capacity cap is requested.
        self._using_feature_strategy = self.config.densify_saliency_lambda != 0 or self.config.max_gaussians > 0
        if self._using_feature_strategy:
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
                max_gaussians=self.config.max_gaussians,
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
        self._guidance_diagnostics: Dict[str, torch.Tensor] = {}
        self._depth_cache = None
        self._free_space_camera = None
        if self.config.guidance_mode in ("depth", "free_space"):
            if (self.config.saliency_weighted_l1 or self.config.beta != 0 or
                self.config.densify_saliency_lambda != 0 or self.config.reconstruction_objective != "stock" or
                self.config.alpha != 1):
                raise ValueError("Depth control requires native photometry, beta0 and densification-lambda0")
            if self.config.guidance_mode == "depth" and not self.config.output_depth_during_training:
                raise ValueError("Depth control requires output_depth_during_training")
            if self.config.guidance_mode == "free_space" and self.config.camera_optimizer.mode != "off":
                raise ValueError("Free-space control requires fixed supplied cameras")
            if self.config.depth_loss_weight > 0 or self.config.guidance_mode == "free_space":
                from .depth_guidance import DepthCache
                if not self.config.geometry_cache_dir:
                    raise ValueError("Depth control requires a training-only geometry cache")
                self._depth_cache = DepthCache(self.config.geometry_cache_dir)
                if (self.config.guidance_mode == "free_space" and
                    self._depth_cache.index.get("confidence_policy") != "floor_filtered"):
                    raise ValueError("Free-space control requires the training-only floor-filtered cache")
        if self.config.guidance_mode == "residual":
            if self.config.perceptual_target_source != "matched_gt":
                raise ValueError("Residual guidance requires matched_gt feature targets")
            if not self.config.enable_perceptual_loss:
                raise ValueError("Residual guidance requires the frozen guide")
            if not self.config.residual_token_layers:
                raise ValueError("Residual guidance requires at least one feature layer")

    # ----- training callback override: build idx->stem map once -----

    def step_post_backward(self, step):
        # Nerfstudio invokes this callback AFTER optimizer updates and gradient
        # logging (Trainer.train_iteration). Gaussian gradients are no longer
        # needed, while gsplat's split/duplicate temporarily copies large
        # parameter and Adam tensors. Keep projected means gradients intact:
        # those separate rasterizer tensors drive adaptive density control.
        if getattr(self, "_using_feature_strategy", True):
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
        if self._depth_cache is not None and self._depth_cache.stems() != set(self._idx_to_stem.values()):
            raise RuntimeError("Depth cache must contain exactly the training images")
        if self._depth_cache is not None:
            import hashlib
            pack = Path(pipeline.datamanager.config.dataparser.data)
            digest = hashlib.sha256((pack / "transforms.json").read_bytes()).hexdigest()
            if digest != self._depth_cache.index["transforms_sha256"]:
                raise RuntimeError("Depth cache uses a different camera/split pack")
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
        """Resolve a dataset index to a full or saliency-only cached guide."""
        if idx is None or self._feature_cache is None:
            return None, None
        stem = self._idx_to_stem.get(idx)
        if stem is None or stem not in self._feature_cache:
            return None, stem
        try:
            if not self.config.enable_perceptual_loss or self.config.beta <= 0:
                guide = SaliencyGuide(self._feature_cache.load_saliency(stem, device=self.device))
            else:
                guide = self._feature_cache.load(stem, device=self.device)
        except Exception as exc:  # pragma: no cover
            logger.warning("FSGR: cache load failed for stem=%s (%s)", stem, exc)
            return None, stem
        return guide, stem

    def get_outputs(self, camera) -> Dict[str, Any]:  # type: ignore[override]
        if self.training and self.config.guidance_mode == "free_space":
            self._free_space_camera = (camera.camera_to_worlds[0].detach().clone(),
                camera.get_intrinsics_matrices()[0].detach().clone(),
                (int(camera.height.item()), int(camera.width.item())))
        outputs = super().get_outputs(camera)
        if (self.training and self.config.guidance_mode == "depth" and
            self.config.depth_gradient_mode != "coupled" and self.config.depth_loss_weight > 0 and
            guidance_schedule(self.step, self.config.depth_warmup_steps, self.config.depth_ramp_steps) > 0):
            from .research.depth_rendering import render_depth_prior
            outputs["depth_prior_render"] = render_depth_prior(self, camera)
        self._last_guide = None
        if getattr(self, "info", None) is not None:
            self.info.pop("saliency_map", None)
        if self.training and self._feature_cache is not None and getattr(self, "info", None) is not None:
            idx = _resolve_idx(None, camera)
            guide, stem = self._lookup_guide(idx)
            if guide is not None:
                if self.config.guidance_mode == "activation":
                    self.info["saliency_map"] = guide.saliency
                self._last_guide = guide
                self._last_stem = stem
            else:
                self._last_guide = None
                self._last_stem = stem
        return outputs

    # ----- losses -----

    def get_loss_dict(self, outputs, batch, metrics_dict=None) -> Dict[str, torch.Tensor]:  # type: ignore[override]
        if self.config.guidance_mode == "free_space":
            return self._get_free_space_loss_dict(outputs, batch, metrics_dict)
        if self.config.guidance_mode == "depth":
            return self._get_depth_loss_dict(outputs, batch, metrics_dict)
        if self.config.guidance_mode == "residual":
            return self._get_residual_loss_dict(outputs, batch, metrics_dict)
        if (not self.config.saliency_weighted_l1 and self.config.alpha == 1 and
            (not self.config.enable_perceptual_loss or self.config.beta <= 0) and
            self.config.reconstruction_objective == "stock"):
            return super().get_loss_dict(outputs, batch, metrics_dict)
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
            "main_loss": self._reconstruction_loss(
                pred_img, gt_img,
                (1 - self.config.ssim_lambda) * out.main_loss + self.config.ssim_lambda * simloss,
            ),
            "perceptual_vggt": out.perceptual,
            "scale_reg": scale_reg,
        }

        if self.training:
            self.camera_optimizer.get_loss_dict(loss_dict)
            if self.config.use_bilateral_grid:
                from nerfstudio.model_components.lib_bilagrid import total_variation_loss

                loss_dict["tv_loss"] = 10 * total_variation_loss(self.bil_grids.grids)

        return loss_dict

    def _reconstruction_loss(self, rgb, gt, original):
        if self.config.reconstruction_objective == "stock" or self.step < self.config.wd_warmup_steps:
            return original
        from .perceptual_objectives import load_wasserstein_metric, regularized_wasserstein_loss

        if self.config.saliency_weighted_l1 or self.config.alpha != 1 or self.config.ssim_lambda != .2:
            raise ValueError("WD-R comparator requires unweighted native 0.8 L1 + 0.2 SSIM")
        if getattr(self, "_wd_metric", None) is None:
            self._wd_metric = load_wasserstein_metric(rgb.device)
        return regularized_wasserstein_loss(
            self._wd_metric, rgb, gt, original, sigma=self.config.wd_sigma,
            gamma=self.config.wd_gamma, original_weight=self.config.wd_original_weight,
        )

    def _get_residual_loss_dict(self, outputs, batch, metrics_dict=None):
        """Stock reconstruction objective plus scheduled, bounded feature guidance."""
        if self.config.perceptual_target_source != "matched_gt":
            raise ValueError("Residual guidance requires matched_gt targets")
        gt = self.composite_with_background(self.get_gt_img(batch["image"]), outputs["background"])
        rgb = outputs["rgb"]
        if "mask" in batch:
            mask = self._downscale_if_required(batch["mask"]).to(self.device)
            gt, rgb = gt * mask, rgb * mask
        # Let native Splatfacto keep its exact RGB, SSIM and auxiliary losses.
        losses = super().get_loss_dict(outputs, batch, metrics_dict)
        photo_reference = losses["main_loss"]
        losses["main_loss"] = self._reconstruction_loss(rgb, gt, losses["main_loss"])
        strength = guidance_schedule(self.step, self.config.guidance_warmup_steps,
                                     self.config.guidance_ramp_steps)
        self._guidance_diagnostics = {}
        if getattr(self, "info", None) is not None:
            self.info.pop("saliency_map", None)
        due = self.step % max(1, self.config.perceptual_every_n_steps) == 0
        if self.config.beta <= 0 and self.step >= self.config.stop_split_at:
            due = False
        if strength == 0 or not due:
            return losses
        with torch.no_grad():
            target = self._render_residual_features(gt.detach())
        # Allocation-only experiments do not need a rendered-image guide
        # backward (or its activation graph). Keep the scalar term detached.
        if self.config.beta <= 0:
            with torch.no_grad():
                predicted = self._render_residual_features(rgb.detach())
        else:
            predicted = self._render_residual_features(rgb)
        grid_side = self.config.perceptual_render_size // 14
        feature, spatial_error = normalized_feature_error(
            predicted, target, (grid_side, grid_side), rgb.shape[:2],
        )
        priority = strength * residual_priority(
            spatial_error, rgb, gt, rgb_scale=self.config.residual_rgb_scale,
            feature_scale=self.config.residual_feature_scale,
        )
        if self.training and getattr(self, "info", None) is not None:
            self.info["saliency_map"] = priority
        auxiliary = strength * self.config.beta * feature
        if self.config.beta > 0 and torch.is_grad_enabled() and rgb.requires_grad:
            # Native main_loss is expressed through outputs['rgb'], before the
            # optional mask multiplication above. Budget in that same space.
            auxiliary, diagnostics = budget_feature_gradient(
                photo_reference, auxiliary, outputs["rgb"], self.config.feature_gradient_ratio,
            )
            self._guidance_diagnostics.update(diagnostics)
        losses["perceptual_vggt"] = auxiliary
        self._guidance_diagnostics.update(feature_error=feature.detach(),
                                           priority_mean=priority.mean(),
                                           guidance_strength=rgb.new_tensor(strength))
        if metrics_dict is not None:
            metrics_dict.update({"guidance/" + k: v for k, v in self._guidance_diagnostics.items()})
        return losses

    def _get_free_space_loss_dict(self, outputs, batch, metrics_dict=None):
        from .research.free_space import sample_free_space, gaussian_empty_space_loss
        losses = super().get_loss_dict(outputs, batch, metrics_dict)
        self._guidance_diagnostics = {}
        strength = guidance_schedule(self.step, self.config.free_space_warmup_steps, self.config.free_space_ramp_steps)
        if not self.training or strength == 0:
            return losses
        index = _resolve_idx(batch, None)
        stem = self._idx_to_stem.get(index)
        if stem is None or self._depth_cache is None or self._free_space_camera is None:
            raise RuntimeError("Free-space control is missing a training camera or prior")
        depth, mask = self._depth_cache.load(stem, self.means.device)
        pose, intrinsic, image_size = self._free_space_camera
        samples = sample_free_space(depth, mask, pose.to(depth), intrinsic.to(depth), image_size,
            seed=self.step*max(1,len(self._idx_to_stem))+index,
            count=self.config.free_space_samples, maximum_fraction=self.config.free_space_maximum_fraction)
        if samples is None:
            return losses
        points, details = samples
        raw = gaussian_empty_space_loss(self.gauss_params, points, self.config.free_space_freeze_shape)
        # Weight zero intentionally retains the same computation and sampling
        # graph as the guided arms, giving a matched disabled-prior control.
        losses["free_space_prior"] = self.config.free_space_weight*strength*raw
        self._guidance_diagnostics.update(free_space_raw=raw.detach(),
            free_space_strength=raw.new_tensor(strength), free_space_samples=raw.new_tensor(len(points)),
            free_space_maximum_z=details["camera_z"].max().detach())
        if metrics_dict is not None:
            metrics_dict.update({"guidance/"+key:value for key,value in self._guidance_diagnostics.items()})
        return losses

    def _get_depth_loss_dict(self, outputs, batch, metrics_dict=None):
        from .depth_guidance import global_local_depth_loss
        losses = super().get_loss_dict(outputs, batch, metrics_dict)
        strength = guidance_schedule(self.step, self.config.depth_warmup_steps, self.config.depth_ramp_steps)
        self._guidance_diagnostics = {}
        if not self.training or self.config.depth_loss_weight <= 0 or strength == 0:
            return losses
        key = "depth" if self.config.depth_gradient_mode == "coupled" else "depth_prior_render"
        rendered_depth = outputs.get(key)
        if rendered_depth is None:
            raise RuntimeError("Expected rendered depth is missing")
        index = _resolve_idx(batch, None)
        stem = self._idx_to_stem.get(index)
        if stem is None or self._depth_cache is None:
            raise RuntimeError("Training camera has no geometric-prior target")
        target, mask = self._depth_cache.load(stem, rendered_depth.device)
        if not mask.any():
            self._guidance_diagnostics["depth_valid_fraction"] = rendered_depth.new_zeros(())
            return losses
        raw, diagnostics = global_local_depth_loss(rendered_depth.squeeze(-1), target, mask,
                                                   self.config.depth_patch_size)
        losses["depth_prior"] = self.config.depth_loss_weight*strength*raw
        self._guidance_diagnostics.update(diagnostics, depth_raw=raw.detach(),
            depth_strength=raw.new_tensor(strength))
        if key != "depth":
            self._guidance_diagnostics["depth_render_parity_max"] = (rendered_depth-outputs["depth"]).detach().abs().max()
        if metrics_dict is not None:
            metrics_dict.update({"guidance/"+k:v for k,v in self._guidance_diagnostics.items()})
        return losses

    def _render_residual_features(self, image):
        """Multiple selected layers from one frozen-guide forward per image."""
        vggt = self._maybe_load_vggt()
        if vggt is None:
            raise RuntimeError("Residual guidance requires an enabled VGGT guide")
        size = int(self.config.perceptual_render_size)
        if size <= 0 or size % 14:
            raise ValueError("Residual guide size must be positive and divisible by VGGT patch size 14")
        chw = torch.nn.functional.interpolate(image.permute(2, 0, 1)[None],
                    size=(size, size), mode="bilinear", align_corners=False)
        layers, start = vggt_aggregate(vggt, chw.unsqueeze(0),
                    checkpoint_forward=self.config.perceptual_gradient_checkpointing)
        # The installed VGGT only materializes selected aggregator outputs;
        # its list has None placeholders at the other block indices.
        available = [i for i, tensor in enumerate(layers) if tensor is not None]
        if not available:
            raise RuntimeError("VGGT returned no materialized feature layers")
        indices = [available[layer] for layer in self.config.residual_token_layers]
        if len(indices) != len(set(indices)):
            raise ValueError("Residual feature layers must be distinct")
        selected = [select_perceptual_tokens(layers, start, layer) for layer in indices]
        self._residual_layer_indices = indices
        if torch.is_grad_enabled() and image.requires_grad and any(not t.requires_grad for t in selected):
            raise RuntimeError("Residual features are detached from rendered RGB")
        return selected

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
