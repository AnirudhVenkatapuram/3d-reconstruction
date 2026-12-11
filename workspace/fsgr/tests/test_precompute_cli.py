"""CLI test for fsgr.precompute_features using a fake VGGT factory."""

from __future__ import annotations

from pathlib import Path

import torch

from fsgr.feature_cache import FeatureCache
from fsgr.precompute_features import main as precompute_main


def test_cli_writes_cache(synthetic_pack: Path, fake_vggt_factory) -> None:
    out_dir = synthetic_pack / "fsgr_cache"
    rc = precompute_main(
        argv=[
            "--pack", str(synthetic_pack),
            "--out", str(out_dir),
            "--image-size", "28",
            "--patch-size", "14",
            "--device", "cpu",
        ],
        vggt_factory=fake_vggt_factory,
    )
    assert rc == 0
    cache = FeatureCache(out_dir)
    # synthetic_pack has 3 images, train_filenames = 2 of them
    assert len(cache) == 2
    for stem in cache.stems():
        guide = cache.load(stem)
        assert guide.semantic.shape == (2, 2, 16)
        assert guide.saliency.shape == (28, 28)


def test_cli_skips_existing(synthetic_pack: Path, fake_vggt_factory) -> None:
    out_dir = synthetic_pack / "fsgr_cache"
    precompute_main(argv=[
        "--pack", str(synthetic_pack), "--out", str(out_dir),
        "--image-size", "28", "--patch-size", "14", "--device", "cpu",
    ], vggt_factory=fake_vggt_factory)
    # Second run with --max-images=1 should still see all old entries.
    precompute_main(argv=[
        "--pack", str(synthetic_pack), "--out", str(out_dir),
        "--image-size", "28", "--patch-size", "14", "--device", "cpu",
        "--max-images", "1",
    ], vggt_factory=fake_vggt_factory)
    cache = FeatureCache(out_dir)
    assert len(cache) >= 2  # didn't lose existing entries


def test_cli_all_frames_picks_up_test_image(synthetic_pack: Path, fake_vggt_factory) -> None:
    out_dir = synthetic_pack / "fsgr_cache"
    precompute_main(argv=[
        "--pack", str(synthetic_pack), "--out", str(out_dir),
        "--image-size", "28", "--patch-size", "14", "--device", "cpu",
        "--all-frames",
    ], vggt_factory=fake_vggt_factory)
    cache = FeatureCache(out_dir)
    assert len(cache) == 3


def test_gt_precompute_disables_autograd(synthetic_pack, fake_vggt):
    enabled = []

    def factory(args):
        def aggregate(model, images):
            enabled.append(torch.is_grad_enabled())
            return model.aggregator(images)
        return fake_vggt, aggregate

    precompute_main(argv=["--pack", str(synthetic_pack), "--image-size", "28", "--device", "cpu"],
                    vggt_factory=factory)
    assert enabled == [False, False]
