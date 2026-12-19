"""Bounded affine per-view illumination from latent l_v."""

from __future__ import annotations

import torch
import torch.nn as nn


class AffineIlluminationMLP(nn.Module):
    """
    Maps (latent, optional ray dir stats) -> per-channel gamma, beta for full image.
    gamma in [gamma_min, gamma_max], beta in [-beta_max, beta_max].
    """

    def __init__(
        self,
        latent_dim: int = 32,
        dir_dim: int = 3,
        hidden: int = 64,
        n_layers: int = 2,
        gamma_min: float = 0.5,
        gamma_max: float = 2.0,
        beta_max: float = 0.25,
    ) -> None:
        super().__init__()
        self.gamma_min = gamma_min
        self.gamma_max = gamma_max
        self.beta_max = beta_max
        in_dim = latent_dim + dir_dim
        layers = []
        d = in_dim
        for _ in range(n_layers):
            layers += [nn.Linear(d, hidden), nn.ReLU(inplace=True)]
            d = hidden
        layers.append(nn.Linear(d, 6))  # 3 gamma logits + 3 beta
        self.mlp = nn.Sequential(*layers)

    def forward(
        self,
        latent: torch.Tensor,
        dir_stats: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            latent: (latent_dim,) or (B, latent_dim)
            dir_stats: (3,) mean view direction or zeros
        Returns:
            gamma, beta: (3,) per channel
        """
        if latent.dim() == 1:
            latent = latent.unsqueeze(0)
        if dir_stats.dim() == 1:
            dir_stats = dir_stats.unsqueeze(0)
        x = torch.cat([latent, dir_stats], dim=-1)
        out = self.mlp(x.float())
        if out.shape[0] == 1:
            out = out[0]
        g_logits, b_raw = out[:3], out[3:]
        g01 = torch.sigmoid(g_logits)
        gamma = self.gamma_min + (self.gamma_max - self.gamma_min) * g01
        beta = self.beta_max * torch.tanh(b_raw)
        return gamma, beta


def apply_affine_rgb(
    rgb_base: torch.Tensor,
    gamma: torch.Tensor,
    beta: torch.Tensor,
) -> torch.Tensor:
    """rgb_base (H,W,3); gamma/beta (3,)"""
    return rgb_base * gamma.view(1, 1, 3) + beta.view(1, 1, 3)


__all__ = ["AffineIlluminationMLP", "apply_affine_rgb"]
