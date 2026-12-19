"""Tests for fsgr.feature_cache: round-trip save/load + manifest."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from fsgr.feature_cache import FeatureCache
from fsgr.feature_extraction import GuideFeatures


def _make_guide(h: int = 28, w: int = 28, h_p: int = 2, w_p: int = 2, c: int = 16) -> GuideFeatures:
    return GuideFeatures(
        semantic=torch.rand(h_p, w_p, c),
        structural=torch.rand(h_p, w_p, c),
        saliency=torch.rand(h, w),
        attention=torch.rand(h, w),
        tokens=torch.rand(h_p * w_p, c),
    )


def test_roundtrip_save_load(tmp_path: Path) -> None:
    cache = FeatureCache(tmp_path / "cache")
    guide = _make_guide()
    cache.save("img_0001", guide, image_h=28, image_w=28, patch_size=14)

    cache2 = FeatureCache(tmp_path / "cache")
    assert "img_0001" in cache2
    assert "img_0001" in cache2.stems()
    loaded = cache2.load("img_0001")
    assert loaded.semantic.shape == guide.semantic.shape
    assert loaded.attention.shape == guide.attention.shape
    assert loaded.saliency.shape == guide.saliency.shape
    assert loaded.tokens.shape == guide.tokens.shape
    # fp16 round-trip -> exact equality fails; require close instead
    assert torch.allclose(loaded.saliency, guide.saliency, atol=1e-3)


def test_manifest_persisted(tmp_path: Path) -> None:
    cache = FeatureCache(tmp_path / "c")
    cache.save("a", _make_guide(), image_h=28, image_w=28, patch_size=14)
    cache.save("b", _make_guide(), image_h=28, image_w=28, patch_size=14)
    assert cache.index_path.is_file()
    cache2 = FeatureCache(tmp_path / "c")
    assert sorted(cache2.stems()) == ["a", "b"]
    assert len(cache2) == 2


def test_missing_stem_raises(tmp_path: Path) -> None:
    cache = FeatureCache(tmp_path / "c")
    with pytest.raises(KeyError):
        cache.load("nope")
    with pytest.raises(KeyError):
        cache.load_saliency("nope")


def test_saliency_only_read_preserves_loss_and_rgb_gradient(tmp_path):
    from fsgr.losses import saliency_weighted_l1
    cache = FeatureCache(tmp_path / "cache")
    cache.save("a", _make_guide(), image_h=28, image_w=28, patch_size=14)
    full = cache.load("a").saliency
    light = cache.load_saliency("a")
    torch.testing.assert_close(light, full, atol=0, rtol=0)
    image = torch.rand(17, 19, 3, requires_grad=True)
    target = torch.rand_like(image)
    losses = [saliency_weighted_l1(image, target, sal, weight_lambda=.5) for sal in (full, light)]
    gradients = [torch.autograd.grad(loss, image)[0] for loss in losses]
    torch.testing.assert_close(losses[0], losses[1], atol=0, rtol=0)
    torch.testing.assert_close(gradients[0], gradients[1], atol=0, rtol=0)


def test_extra_payload(tmp_path: Path) -> None:
    cache = FeatureCache(tmp_path / "c")
    cache.save("x", _make_guide(), image_h=28, image_w=28, patch_size=14, extra={"depth": np.zeros((28, 28))})
    # Extras are stored alongside but do not appear in the manifest -- main goal is round-trip safety.
    npz_path = (tmp_path / "c" / "x.npz")
    with np.load(npz_path) as d:
        assert "depth" in d.files


def test_extra_collision_raises(tmp_path: Path) -> None:
    cache = FeatureCache(tmp_path / "c")
    with pytest.raises(KeyError):
        cache.save(
            "x",
            _make_guide(),
            image_h=28,
            image_w=28,
            patch_size=14,
            extra={"saliency": np.zeros((4, 4))},
        )
