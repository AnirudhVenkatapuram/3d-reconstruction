import torch

from ssas.feature_cache import FeatureCache
from ssas.feature_extraction import TokenFeatures


def test_feature_cache_roundtrip(tmp_path):
    cache = FeatureCache(tmp_path / "cache")
    feat = TokenFeatures(
        tokens=torch.randn(4, 6, 8),
        global_emb=torch.randn(8),
        patch_size=16,
        image_h=64,
        image_w=96,
    )
    cache.save("img_001", feat)
    assert "img_001" in cache
    loaded = cache.load("img_001")
    assert loaded.tokens.shape == feat.tokens.shape
