"""Bare-bones FSGR trainer for ablations.

Reuses :mod:`fsgr.losses` and :mod:`fsgr.feature_steered_strategy`.  The
real ``rasterize`` step is provided by gsplat at runtime; tests inject a
fake ``render_fn`` so the smoke test can run on CPU.
"""

from __future__ import annotations

import argparse
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence

import torch

from ..feature_cache import FeatureCache
from ..feature_extraction import GuideFeatures
from ..losses import fsgr_total_loss
from .data import StandaloneFrame, init_random_gaussians, load_pack

logger = logging.getLogger(__name__)


RenderFn = Callable[
    [Dict[str, torch.Tensor], StandaloneFrame],  # (gaussian_params, frame)
    torch.Tensor,                                # rendered (H, W, 3)
]


@dataclass
class StandaloneConfig:
    pack_root: Path
    output_dir: Path
    feature_cache_dir: Optional[Path] = None
    n_initial_gaussians: int = 4096
    learning_rate: float = 1e-3
    max_steps: int = 1000
    alpha: float = 1.0
    beta: float = 0.1
    saliency_weighted_l1: bool = True
    saliency_l1_lambda: float = 1.0
    seed: int = 0
    images_subdir: Optional[str] = None
    split: str = "train"
    max_frames: int = 0
    log_every: int = 50
    pred_token_layer: int = -1


def _identity_render(params: Dict[str, torch.Tensor], frame: StandaloneFrame) -> torch.Tensor:
    """A test-only renderer that just returns a learnable copy of GT.

    Used by ``test_standalone_smoke``: it avoids needing CUDA / gsplat while
    still exercising the data loader, cache, loss path, and gradient flow.
    """
    if "test_pred" not in params:
        params["test_pred"] = torch.nn.Parameter(frame.image_hw.clone() * 0.5)
    return params["test_pred"]


def _load_optional_cache(cfg: StandaloneConfig) -> Optional[FeatureCache]:
    if cfg.feature_cache_dir is None:
        return None
    if not cfg.feature_cache_dir.is_dir():
        logger.warning("standalone: feature_cache_dir %s missing; perceptual loss disabled",
                       cfg.feature_cache_dir)
        return None
    return FeatureCache(cfg.feature_cache_dir)


def run_one_iteration(
    cfg: StandaloneConfig,
    frame: StandaloneFrame,
    params: Dict[str, torch.Tensor],
    cache: Optional[FeatureCache],
    render_fn: RenderFn,
) -> Dict[str, torch.Tensor]:
    """Forward + loss for a single frame.  Returns the loss dict (no .backward()).

    This function is the unit of work tested by ``test_standalone_smoke``.
    """
    pred = render_fn(params, frame)

    guide: Optional[GuideFeatures] = None
    if cache is not None and frame.stem in cache:
        guide = cache.load(frame.stem)

    out = fsgr_total_loss(
        pred_img=pred,
        gt_img=frame.image_hw.to(pred),
        pred_tokens=None,
        gt_tokens=guide.tokens if guide is not None else None,
        saliency=guide.saliency if guide is not None else None,
        alpha=cfg.alpha,
        beta=cfg.beta,
        saliency_weighted=cfg.saliency_weighted_l1,
        saliency_l1_lambda=cfg.saliency_l1_lambda,
    )
    return {"main_loss": out.main_loss, "perceptual_vggt": out.perceptual, "total": out.total}


def train(
    cfg: StandaloneConfig,
    *,
    render_fn: Optional[RenderFn] = None,
    frames: Optional[List[StandaloneFrame]] = None,
) -> Dict[str, float]:
    """Run the standalone trainer.  Returns a tiny summary dict.

    ``render_fn`` defaults to a real gsplat-based renderer when ``None`` and
    CUDA is available; tests pass a fake one.
    """
    if frames is None:
        frames = load_pack(
            cfg.pack_root,
            images_subdir=cfg.images_subdir,
            split=cfg.split,
            max_frames=cfg.max_frames,
        )
    if not frames:
        raise RuntimeError(f"no frames found under {cfg.pack_root}")

    params = init_random_gaussians(cfg.n_initial_gaussians, seed=cfg.seed)
    params = {k: torch.nn.Parameter(v) for k, v in params.items()}

    if render_fn is None:
        render_fn = _gsplat_render_fn  # type: ignore[assignment]

    cache = _load_optional_cache(cfg)
    optim = torch.optim.Adam([p for p in params.values() if isinstance(p, torch.nn.Parameter)], lr=cfg.learning_rate)
    history: List[float] = []
    for step in range(cfg.max_steps):
        frame = frames[step % len(frames)]
        loss_dict = run_one_iteration(cfg, frame, params, cache, render_fn)
        loss = loss_dict["total"]
        optim.zero_grad(set_to_none=True)
        loss.backward()
        optim.step()
        history.append(float(loss.detach()))
        if step % cfg.log_every == 0:
            logger.info("step=%d loss=%.4f main=%.4f perc=%.4f",
                        step, loss.item(), loss_dict["main_loss"].item(), loss_dict["perceptual_vggt"].item())

    cfg.output_dir.mkdir(parents=True, exist_ok=True)
    torch.save(
        {k: v.detach().cpu() for k, v in params.items() if isinstance(v, torch.nn.Parameter)},
        cfg.output_dir / "fsgr_standalone_params.pt",
    )
    return {
        "n_frames": float(len(frames)),
        "n_gaussians": float(cfg.n_initial_gaussians),
        "loss_first": history[0] if history else float("nan"),
        "loss_last": history[-1] if history else float("nan"),
    }


def _gsplat_render_fn(params: Dict[str, torch.Tensor], frame: StandaloneFrame) -> torch.Tensor:  # pragma: no cover
    """Real renderer (GPU only).  Skipped under CPU pytest."""
    from gsplat.rendering import rasterization  # type: ignore

    means = params["means"]
    scales = params["scales"]
    quats = params["quats"]
    opacities = params["opacities"]
    colors = params["features_dc"]

    H, W = frame.image_hw.shape[:2]
    viewmat = torch.linalg.inv(frame.c2w).unsqueeze(0)
    K = frame.intrinsics_K.unsqueeze(0)
    rendered, _, _ = rasterization(
        means=means,
        quats=quats,
        scales=torch.exp(scales),
        opacities=torch.sigmoid(opacities).squeeze(-1),
        colors=colors,
        viewmats=viewmat,
        Ks=K,
        width=W,
        height=H,
    )
    return rendered.squeeze(0)


def _build_argparser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="fsgr.standalone.train_standalone")
    p.add_argument("--pack", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--feature-cache-dir", type=Path, default=None)
    p.add_argument("--n-initial-gaussians", type=int, default=4096)
    p.add_argument("--max-steps", type=int, default=1000)
    p.add_argument("--learning-rate", type=float, default=1e-3)
    p.add_argument("--alpha", type=float, default=1.0)
    p.add_argument("--beta", type=float, default=0.1)
    p.add_argument("--saliency-l1-lambda", type=float, default=1.0)
    p.add_argument("--no-saliency-weighted-l1", action="store_true")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--max-frames", type=int, default=0)
    p.add_argument("--split", type=str, default="train", choices=("all", "train", "test"))
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:  # pragma: no cover
    args = _build_argparser().parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    cfg = StandaloneConfig(
        pack_root=args.pack,
        output_dir=args.output_dir,
        feature_cache_dir=args.feature_cache_dir,
        n_initial_gaussians=args.n_initial_gaussians,
        learning_rate=args.learning_rate,
        max_steps=args.max_steps,
        alpha=args.alpha,
        beta=args.beta,
        saliency_weighted_l1=not args.no_saliency_weighted_l1,
        saliency_l1_lambda=args.saliency_l1_lambda,
        seed=args.seed,
        max_frames=args.max_frames,
        split=args.split,
    )
    summary = train(cfg)
    logger.info("standalone done: %s", summary)
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())


__all__ = ["StandaloneConfig", "run_one_iteration", "train", "_identity_render", "main"]
