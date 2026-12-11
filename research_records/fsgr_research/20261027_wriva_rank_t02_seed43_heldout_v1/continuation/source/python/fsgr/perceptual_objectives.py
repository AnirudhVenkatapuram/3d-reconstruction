"""Adapter for the published WD-R comparator, using the authors' WD code.

Sources and reproduction limits are in docs/evidence_based_revision.md.
No reimplementation or random-weight fallback is provided.
"""
from __future__ import annotations

import math

import torch


def load_wasserstein_metric(device):
    try:
        from wasserstein_distortion import VGG16WassersteinDistortion
    except ImportError as exc:
        raise RuntimeError(
            "WD-R requires the authors' wasserstein_distortion package. "
            "See fsgr/docs/evidence_based_revision.md for the pinned source "
            "and Python 3.11 compatibility import."
        ) from exc
    with torch.random.fork_rng(devices=[]):
        metric = VGG16WassersteinDistortion().to(device).eval()
    return metric.requires_grad_(False)


def regularized_wasserstein_loss(metric, rgb, gt, original, *, sigma=4., gamma=.028,
                                original_weight=1. / .09):
    """Paper Eq. 6: gamma * (WD + original_weight * original_3dgs_loss).

    sigma is in image pixels; the upstream API accepts log2(sigma).
    Full-resolution RGB in [0,1] and the upstream three image scales are used.
    gamma=.028 is the paper's Mip-NeRF360 outdoor setting, a starting setting
    for WRIVA rather than a calibrated reproduction on that dataset.
    """
    if not all(math.isfinite(v) and v > 0 for v in (sigma, gamma, original_weight)):
        raise ValueError("WD-R scales must be finite and positive")
    pred = rgb.permute(2, 0, 1)[None]
    target = gt.detach().permute(2, 0, 1)[None]
    log_sigma = pred.new_full((1, 1, *rgb.shape[:2]), math.log2(sigma))
    wd = metric.eval()(pred, target, log_sigma, num_scales=3)
    return gamma * (wd + original_weight * original)
