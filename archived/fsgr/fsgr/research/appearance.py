"""Sparse, bounded appearance updates on immutable Gaussian geometry."""
from __future__ import annotations

import torch


class AppearanceBank(torch.nn.Module):
    """Each selected Gaussian owns a degree-1 residual appearance function.

    Bounding the *evaluated RGB residual* bounds the final composited RGB
    change by epsilon too, provided geometry/opacity/background stay fixed.
    This is a color-change bound, not a guarantee about any perceptual metric.
    """

    def __init__(self, indices: torch.Tensor, epsilon: float = .05, degree: int = 1, enforce_bound: bool = True):
        super().__init__()
        if epsilon <= 0 or indices.ndim != 1 or indices.unique().numel() != indices.numel():
            raise ValueError("Need positive epsilon and distinct one-dimensional indices")
        self.epsilon = float(epsilon)
        if degree not in (0, 1):
            raise ValueError("Pilot supports degree zero or one")
        self.degree = degree
        self.enforce_bound = bool(enforce_bound)
        self.register_buffer("indices", indices.long())
        self.coefficients = torch.nn.Parameter(torch.zeros(len(indices), (degree+1)**2, 3, device=indices.device))

    def bounded(self, evaluated_residual: torch.Tensor) -> torch.Tensor:
        return self.epsilon * (torch.tanh(evaluated_residual) if self.enforce_bound else evaluated_residual)

    def export(self):
        return {"kind":"point_appearance", "indices":self.indices.cpu(),
                "coefficients":self.coefficients.detach().cpu(), "epsilon":self.epsilon,
                "degree":self.degree, "enforce_bound":self.enforce_bound}


def combine_image_gradients(photo: torch.Tensor, feature: torch.Tensor, ratio: float = .25):
    """Route a normalized feature gradient, rejecting its photo-conflicting part.

    The resulting feature direction has nonnegative dot product with the
    photo direction and norm at most ratio times the photo norm. These are
    local gradient properties, not global optimization guarantees.
    """
    if ratio < 0:
        raise ValueError("ratio must be nonnegative")
    p, f = photo.detach(), feature.detach()
    p2 = p.square().sum()
    dot = (p * f).sum()
    aligned = f - torch.minimum(dot, dot.new_zeros(())) / p2.clamp_min(1e-20) * p
    scale = ratio * p.norm() / aligned.norm().clamp_min(1e-20)
    routed = aligned * scale
    return p + routed, {"photo_norm": float(p.norm()), "feature_norm": float(f.norm()),
        "cosine": float(dot / (p.norm() * f.norm()).clamp_min(1e-20)),
        "feature_scale": float(scale), "routed_norm": float(routed.norm())}


def select_indices(scores: torch.Tensor, count: int, mode: str, seed: int = 42):
    """Return deterministic selected identities; score computation is external."""
    if not 0 <= count <= scores.numel():
        raise ValueError("invalid count")
    if mode == "random":
        return torch.randperm(scores.numel(), generator=torch.Generator().manual_seed(seed))[:count].to(scores.device)
    if mode == "utility":
        return torch.topk(scores, count, sorted=False).indices
    raise ValueError(mode)
