"""End-to-end CPU smoke test for the standalone trainer.

Uses the in-test ``_identity_render`` so no gsplat/CUDA is required.  Verifies
the data loader, optional cache, loss path, and gradient flow line up.
"""

from __future__ import annotations

from pathlib import Path

import torch

from fsgr.feature_cache import FeatureCache
from fsgr.feature_extraction import GuideFeatures
from fsgr.standalone.data import load_pack
from fsgr.standalone.train_standalone import (
    StandaloneConfig,
    _identity_render,
    run_one_iteration,
    train,
)


def _seed_cache(pack_root: Path, h: int = 28, w: int = 28) -> Path:
    cache_dir = pack_root / "fsgr_cache"
    cache = FeatureCache(cache_dir)
    g = GuideFeatures(
        semantic=torch.rand(2, 2, 16),
        structural=torch.rand(2, 2, 16),
        saliency=torch.rand(h, w),
        attention=torch.rand(h, w),
        tokens=torch.rand(4, 16),
    )
    for stem in ("image_000000", "image_000001"):
        cache.save(stem, g, image_h=h, image_w=w, patch_size=14)
    return cache_dir


def test_load_pack(synthetic_pack: Path) -> None:
    frames = load_pack(synthetic_pack, split="train")
    assert len(frames) == 2
    assert frames[0].image_hw.shape == (28, 28, 3)
    assert frames[0].intrinsics_K.shape == (3, 3)
    assert frames[0].c2w.shape == (4, 4)


def test_run_one_iteration_grads_flow(synthetic_pack: Path) -> None:
    cache_dir = _seed_cache(synthetic_pack)
    cfg = StandaloneConfig(
        pack_root=synthetic_pack,
        output_dir=synthetic_pack / "out",
        feature_cache_dir=cache_dir,
        n_initial_gaussians=8,
        max_steps=1,
    )
    frames = load_pack(synthetic_pack, split="train")
    cache = FeatureCache(cache_dir)
    params: dict = {}  # _identity_render allocates its own learnable param
    losses = run_one_iteration(cfg, frames[0], params, cache, _identity_render)
    assert "main_loss" in losses and "perceptual_vggt" in losses and "total" in losses
    losses["total"].backward()
    pred = params["test_pred"]
    assert pred.grad is not None
    assert pred.grad.abs().sum().item() > 0.0


def test_train_few_steps_decreases_loss(synthetic_pack: Path) -> None:
    """Drive the loss loop by hand on a single frame.

    We bypass ``train()``'s built-in Adam (which optimizes Gaussian params)
    because :func:`_identity_render` is a stand-in renderer that uses its own
    learnable RGB tensor.  This test asserts the loss path actually trains
    that tensor down, which is what we care about for CPU smoke validation.
    """
    cache_dir = _seed_cache(synthetic_pack)
    cfg = StandaloneConfig(
        pack_root=synthetic_pack,
        output_dir=synthetic_pack / "out",
        feature_cache_dir=cache_dir,
        n_initial_gaussians=4,
        max_steps=20,
        learning_rate=5e-2,
        log_every=1000,
    )
    frames = load_pack(synthetic_pack, split="train")
    cache = FeatureCache(cache_dir)
    pred = torch.nn.Parameter(torch.zeros_like(frames[0].image_hw))
    params = {"test_pred": pred}
    optim = torch.optim.Adam([pred], lr=cfg.learning_rate)
    losses = []
    for _ in range(cfg.max_steps):
        out = run_one_iteration(cfg, frames[0], params, cache, _identity_render)
        loss = out["total"]
        optim.zero_grad(set_to_none=True)
        loss.backward()
        optim.step()
        losses.append(float(loss.detach()))
    assert losses[-1] < losses[0]


def test_train_function_smokes(synthetic_pack: Path) -> None:
    """``train()`` itself runs end-to-end and persists params."""
    cache_dir = _seed_cache(synthetic_pack)
    cfg = StandaloneConfig(
        pack_root=synthetic_pack,
        output_dir=synthetic_pack / "out",
        feature_cache_dir=cache_dir,
        n_initial_gaussians=4,
        max_steps=2,
        learning_rate=1e-2,
        log_every=1000,
    )
    summary = train(cfg, render_fn=_identity_render)
    assert summary["n_frames"] == 2
    assert (cfg.output_dir / "fsgr_standalone_params.pt").is_file()
