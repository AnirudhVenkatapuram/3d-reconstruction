"""CLI test for fsgr.precompute_features using a fake VGGT factory."""

from __future__ import annotations

from pathlib import Path

import torch
import pytest

from fsgr.feature_cache import FeatureCache
from fsgr.precompute_features import main as precompute_main


def test_default_factory_retains_original_layer_indices(monkeypatch):
    from argparse import Namespace
    from types import SimpleNamespace
    from fsgr import vggt_backbone
    from fsgr.precompute_features import _default_vggt_factory

    model = SimpleNamespace(aggregator=SimpleNamespace(depth=24, cached_layer_indices={4, 11, 17, 23}))
    monkeypatch.setattr(vggt_backbone, "load_frozen_vggt", lambda *a, **kw: model)
    actual, _ = _default_vggt_factory(Namespace(device="cpu", vggt_checkpoint="fake",
        vggt_path=None, image_size=518, patch_size=14))
    assert actual.aggregator.cached_layer_indices == set(range(24))


def test_failed_forward_cannot_report_success(synthetic_pack, fake_vggt):
    def factory(args):
        def aggregate(model, images):
            raise RuntimeError("broken guide")
        return fake_vggt, aggregate
    with pytest.raises(RuntimeError, match="Incomplete guide cache: 2 failed"):
        precompute_main(argv=["--pack", str(synthetic_pack), "--image-size", "28", "--device", "cpu"],
                        vggt_factory=factory)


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


def test_direct_rank_matches_cached_feature_derivation(synthetic_pack, fake_vggt_factory):
    from fsgr.research.guide_maps import derive_map
    plain, ranked = synthetic_pack / "plain", synthetic_pack / "ranked"
    args = ["--pack", str(synthetic_pack), "--image-size", "28", "--device", "cpu"]
    precompute_main(args + ["--out", str(plain)], vggt_factory=fake_vggt_factory)
    precompute_main(args + ["--out", str(ranked), "--saliency-kind", "saliency_rank"], vggt_factory=fake_vggt_factory)
    a, b = FeatureCache(plain), FeatureCache(ranked)
    for stem in a.stems():
        guide = a.load(stem)
        expected = derive_map("saliency_rank", guide.semantic, torch.zeros(3, 28, 28), (28, 28)).half().float()
        torch.testing.assert_close(b.load_saliency(stem), expected, rtol=0, atol=0)
