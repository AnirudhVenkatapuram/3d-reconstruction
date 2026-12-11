import torch

from ssas.raster.semantic_pool import pool_to_token_grid


def test_pool_to_token_grid():
    x = torch.randn(32, 48, 16)
    y = pool_to_token_grid(x, 4, 6)
    assert y.shape == (4, 6, 16)
