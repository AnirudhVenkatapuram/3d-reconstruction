"""SsasModel: Splatfacto + affine illumination + token semantic loss."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import torch
import torch.nn as nn

from nerfstudio.models.splatfacto import SplatfactoModel

from .config import SsasModelConfig
from .feature_cache import FeatureCache
from .illumination import AffineIlluminationMLP, apply_affine_rgb
from .losses import ssas_total_loss

logger = logging.getLogger(__name__)


def _resolve_idx(batch: Optional[Dict[str, Any]], camera) -> Optional[int]:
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


class SsasModel(SplatfactoModel):
    config: SsasModelConfig

    def populate_modules(self) -> None:  # type: ignore[override]
        super().populate_modules()
        n_train = self.num_train_data
        self.view_latents = nn.Embedding(n_train, self.config.latent_dim)
        torch.nn.init.normal_(self.view_latents.weight, std=0.01)

        self.illum_mlp = AffineIlluminationMLP(
            latent_dim=self.config.latent_dim,
            gamma_min=self.config.gamma_min,
            gamma_max=self.config.gamma_max,
            beta_max=self.config.beta_max,
        )

        self._feature_cache: Optional[FeatureCache] = None
        if self.config.feature_cache_dir:
            cache_path = Path(self.config.feature_cache_dir)
            if cache_path.is_dir():
                try:
                    self._feature_cache = FeatureCache(cache_path)
                    logger.info("SSAS: loaded cache (%d) from %s", len(self._feature_cache), cache_path)
                except Exception as exc:  # pragma: no cover
                    logger.warning("SSAS: cache load failed: %s", exc)

        self._idx_to_stem: Dict[int, str] = {}
        self._last_tokens = None
        self._last_stem: Optional[str] = None
        self._lpips_fn = None

        # Semantic Gaussian parameters (N, semantic_dim)
        n_gauss = self.means.shape[0]
        self.gauss_params["semantics"] = nn.Parameter(
            torch.randn(n_gauss, self.config.semantic_dim, device=self.device) * 0.01
        )

    def get_training_callbacks(self, training_callback_attributes):  # type: ignore[override]
        cbs = super().get_training_callbacks(training_callback_attributes)
        try:
            pipeline = training_callback_attributes.pipeline
            train_ds = pipeline.datamanager.train_dataset  # type: ignore[union-attr]
            self._idx_to_stem = {
                i: Path(str(p)).stem for i, p in enumerate(train_ds.image_filenames)
            }
        except Exception as exc:  # pragma: no cover
            logger.warning("SSAS: idx->stem map failed: %s", exc)
        return cbs

    def _lookup_tokens(self, idx: Optional[int]):
        if idx is None or self._feature_cache is None:
            return None, None
        stem = self._idx_to_stem.get(idx)
        if stem is None or stem not in self._feature_cache:
            return None, stem
        try:
            feat = self._feature_cache.load(stem, device=self.device)
            return feat.tokens, stem
        except Exception:  # pragma: no cover
            return None, stem

    def _get_view_latent(self, idx: Optional[int]) -> torch.Tensor:
        if idx is None:
            return torch.zeros(self.config.latent_dim, device=self.device)
        if idx < self.view_latents.num_embeddings:
            return self.view_latents(torch.tensor([idx], device=self.device))[0]
        return torch.zeros(self.config.latent_dim, device=self.device)

    def _render_semantic_map(self, camera, sem: torch.Tensor) -> Optional[torch.Tensor]:
        """Best-effort semantic map via 3-channel rasterization."""
        try:
            c = min(self.config.raster_semantic_channels, sem.shape[-1])
            # Reuse parent raster path: treat first c dims as precomputed colors
            means = self.means
            quats = self.quats
            scales = self.scales
            opacities = torch.sigmoid(self.opacities).squeeze(-1)
            colors = sem[:, :c]
            from gsplat.rendering import rasterization

            viewmat = camera.camera_to_worlds.inverse()[0:1]
            k = camera.get_intrinsics_matrices()[0:1]
            h, w = int(camera.height.item()), int(camera.width.item())
            render, _, _ = rasterization(
                means=means,
                quats=quats,
                scales=torch.exp(scales),
                opacities=opacities,
                colors=colors,
                viewmats=viewmat,
                Ks=k,
                width=w,
                height=h,
            )
            if render.dim() == 4:
                return render[0].permute(1, 2, 0)
            return render.permute(1, 2, 0)
        except Exception as exc:  # pragma: no cover
            logger.debug("SSAS semantic raster skipped: %s", exc)
            return None

    def get_outputs(self, camera) -> Dict[str, Any]:  # type: ignore[override]
        outputs = super().get_outputs(camera)
        rgb = outputs["rgb"]
        idx = _resolve_idx(None, camera)
        latent = self._get_view_latent(idx)

        if self.config.use_affine_illumination and self.training:
            d = torch.zeros(3, device=self.device)
            gamma, beta = self.illum_mlp(latent, d)
            outputs["rgb"] = apply_affine_rgb(rgb, gamma, beta)
            outputs["rgb_base"] = rgb

        tokens, stem = self._lookup_tokens(idx)
        self._last_tokens = tokens
        self._last_stem = stem

        if self.config.enable_semantic_loss and "semantics" in self.gauss_params:
            sem_map = self._render_semantic_map(camera, self.gauss_params["semantics"])
            if sem_map is not None:
                outputs["semantics"] = sem_map

        return outputs

    def _maybe_lpips(self, pred: torch.Tensor, gt: torch.Tensor) -> torch.Tensor:
        if not self.config.enable_lpips or self.config.lambda_lpips <= 0:
            return pred.new_zeros(())
        if self._lpips_fn is None:
            try:
                from torchmetrics.image.lpip import LearnedPerceptualImagePatchSimilarity

                self._lpips_fn = LearnedPerceptualImagePatchSimilarity(net_type="vgg").to(self.device)
            except Exception:  # pragma: no cover
                return pred.new_zeros(())
        p = pred.permute(2, 0, 1)[None].float()
        g = gt.permute(2, 0, 1)[None].float()
        return self._lpips_fn(p, g).mean()

    def get_loss_dict(self, outputs, batch, metrics_dict=None) -> Dict[str, torch.Tensor]:  # type: ignore[override]
        gt_img = self.composite_with_background(self.get_gt_img(batch["image"]), outputs["background"])
        pred_img = outputs["rgb"]

        if "mask" in batch:
            mask = self._downscale_if_required(batch["mask"]).to(self.device)
            gt_img = gt_img * mask
            pred_img = pred_img * mask

        idx = _resolve_idx(batch, None)
        tokens = self._last_tokens
        if tokens is None:
            tokens, _ = self._lookup_tokens(idx)

        rendered_sem = outputs.get("semantics")
        lpips_val = self._maybe_lpips(pred_img, gt_img)

        out = ssas_total_loss(
            pred_img,
            gt_img,
            rendered_sem=rendered_sem,
            target_tokens=tokens,
            lpips_val=lpips_val,
            lambda_semantic=self.config.lambda_semantic,
            lambda_lpips=self.config.lambda_lpips,
            ssim_lambda=self.config.ssim_lambda,
            ssim_fn=self.ssim,
        )

        loss_dict: Dict[str, torch.Tensor] = {
            "main_loss": out.main_loss,
            "semantic": out.semantic,
            "lpips": out.lpips,
        }

        if self.config.use_scale_regularization and self.step % 10 == 0:
            scale_exp = torch.exp(self.scales)
            scale_reg = (
                torch.maximum(
                    scale_exp.amax(dim=-1) / scale_exp.amin(dim=-1),
                    torch.tensor(self.config.max_gauss_ratio, device=self.device),
                )
                - self.config.max_gauss_ratio
            )
            loss_dict["scale_reg"] = 0.1 * scale_reg.mean()
        else:
            loss_dict["scale_reg"] = torch.tensor(0.0, device=self.device)

        if self.training:
            self.camera_optimizer.get_loss_dict(loss_dict)

        return loss_dict

    def get_param_groups(self) -> Dict[str, list]:  # type: ignore[override]
        groups = super().get_param_groups()
        groups["view_latents"] = list(self.view_latents.parameters())
        groups["illum_mlp"] = list(self.illum_mlp.parameters())
        if "semantics" in self.gauss_params:
            groups["semantics"] = [self.gauss_params["semantics"]]
        return groups


__all__ = ["SsasModel"]
