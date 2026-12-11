"""Training-image guide alternatives for a controlled saliency experiment.

These are spatial importance hypotheses, not attention weights. All three
alternatives use the same final pixel-rank rule (mean .5) to control weight
strength. Ties retain equal weights; constants therefore produce plain L1.
"""
import torch
import torch.nn.functional as F


def local_contrast(features):
    """Mean squared feature difference to existing four-connected neighbors."""
    if features.ndim != 3:
        raise ValueError("Expected H,W,C features")
    out = torch.zeros_like(features[..., 0])
    count = torch.zeros_like(out)
    horizontal = .5 * (features[:, 1:] - features[:, :-1]).square().sum(-1)
    vertical = .5 * (features[1:] - features[:-1]).square().sum(-1)
    out[:, 1:] += horizontal
    out[:, :-1] += horizontal
    out[1:] += vertical
    out[:-1] += vertical
    count[:, 1:] += 1
    count[:, :-1] += 1
    count[1:] += 1
    count[:-1] += 1
    return out / count.clamp_min(1)


def feature_contrast(features):
    """Remove per-token amplitude before comparing neighboring features."""
    return local_contrast(F.normalize(features.float(), dim=-1, eps=1e-8))


def percentile_map(values, size):
    """Upsample then map to tie-aware midranks in [0,1] without random ties."""
    if values.ndim != 2 or not torch.isfinite(values).all():
        raise ValueError("Expected a finite H,W map")
    values = F.interpolate(values[None, None].float(), size=size,
                           mode="bilinear", align_corners=False)[0, 0]
    _, inverse, counts = torch.unique(values.flatten(), sorted=True,
                                      return_inverse=True, return_counts=True)
    midpoint = (counts.cumsum(0).float() - .5 * counts.float()) / values.numel()
    return midpoint[inverse].reshape(values.shape)


def derive_map(kind, semantic, rgb, size):
    if kind == "saliency_rank":
        raw = semantic.float().norm(dim=-1)
    elif kind == "feature_contrast":
        raw = feature_contrast(semantic)
    elif kind == "rgb_edges":
        # Identical patch grid and interpolation as the learned-feature maps.
        patch_rgb = F.adaptive_avg_pool2d(rgb[None].float(), semantic.shape[:2])[0].permute(1, 2, 0)
        raw = local_contrast(patch_rgb)
    else:
        raise ValueError("Unknown guide alternative: " + kind)
    return percentile_map(raw, size)
