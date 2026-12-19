"""Tests for fsgr.feature_extraction with the FakeVGGT shape contract."""

from __future__ import annotations

import torch

from fsgr.feature_extraction import (
    GuideFeatures,
    extract_guide_features,
    sample_saliency_at_pixels,
    saliency_from_tokens,
    select_perceptual_tokens,
)


def test_extract_guide_features_shapes(fake_vggt) -> None:
    cfg = fake_vggt.cfg
    images = torch.rand(1, 1, 3, cfg.img_size, cfg.img_size)
    tokens_list, patch_start_idx = fake_vggt.aggregator(images)

    out = extract_guide_features(
        list(tokens_list), patch_start_idx,
        image_h=cfg.img_size, image_w=cfg.img_size,
        patch_size=cfg.patch_size,
    )
    assert len(out) == 1 and len(out[0]) == 1
    g: GuideFeatures = out[0][0]

    h_p, w_p = cfg.img_size // cfg.patch_size, cfg.img_size // cfg.patch_size
    assert g.semantic.shape == (h_p, w_p, 2 * cfg.embed_dim)
    assert g.structural.shape == (h_p, w_p, 2 * cfg.embed_dim)
    assert g.saliency.shape == (cfg.img_size, cfg.img_size)
    assert g.attention.shape == (cfg.img_size, cfg.img_size)
    assert g.tokens.shape == (h_p * w_p, 2 * cfg.embed_dim)


def test_saliency_in_unit_range(fake_vggt) -> None:
    cfg = fake_vggt.cfg
    images = torch.rand(1, 1, 3, cfg.img_size, cfg.img_size)
    tokens_list, patch_start_idx = fake_vggt.aggregator(images)
    out = extract_guide_features(
        list(tokens_list), patch_start_idx,
        image_h=cfg.img_size, image_w=cfg.img_size,
        patch_size=cfg.patch_size,
    )[0][0]
    assert float(out.saliency.min()) >= 0.0 - 1e-6
    assert float(out.saliency.max()) <= 1.0 + 1e-6
    assert float(out.attention.min()) >= 0.0 - 1e-6
    assert float(out.attention.max()) <= 1.0 + 1e-6


def test_saliency_from_tokens_invariance() -> None:
    """Constant tokens -> normalised saliency is uniform 0 (everything tied)."""
    grid = torch.ones(1, 1, 2, 2, 4)
    out = saliency_from_tokens(grid, image_h=14, image_w=14)
    assert out.shape == (1, 1, 14, 14)
    # When all values are equal, min == max so we end up with 0 by definition.
    assert torch.allclose(out, torch.zeros_like(out), atol=1e-5)


def test_select_perceptual_tokens(fake_vggt) -> None:
    cfg = fake_vggt.cfg
    images = torch.rand(1, 1, 3, cfg.img_size, cfg.img_size)
    tokens_list, patch_start_idx = fake_vggt.aggregator(images)
    sel = select_perceptual_tokens(list(tokens_list), patch_start_idx, layer=-1)
    h_p, w_p = cfg.img_size // cfg.patch_size, cfg.img_size // cfg.patch_size
    assert sel.shape == (1, 1, h_p * w_p, 2 * cfg.embed_dim)


def test_sample_saliency_at_pixels_bilinear() -> None:
    sal = torch.zeros(10, 10)
    sal[5, 5] = 1.0
    pix = torch.tensor([[5.0, 5.0], [-1.0, -1.0], [9.0, 9.0]])
    sampled = sample_saliency_at_pixels(sal, pix)
    assert sampled.shape == (3,)
    assert sampled[0].item() > 0.5  # near the spike
    assert sampled[1].item() == 0.0  # OOB
