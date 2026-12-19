import torch

from ssas.illumination import AffineIlluminationMLP, apply_affine_rgb


def test_affine_bounds():
    mlp = AffineIlluminationMLP(latent_dim=8)
    latent = torch.randn(8)
    gamma, beta = mlp(latent, torch.zeros(3))
    assert gamma.min() >= 0.5 and gamma.max() <= 2.0
    assert beta.abs().max() <= 0.25 + 1e-5


def test_apply_affine_rgb():
    rgb = torch.ones(4, 4, 3)
    g = torch.ones(3) * 2.0
    b = torch.zeros(3)
    out = apply_affine_rgb(rgb, g, b)
    assert out.shape == rgb.shape
    assert torch.allclose(out, torch.full_like(rgb, 2.0))
