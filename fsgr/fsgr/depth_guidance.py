"""Experimental soft-depth control inspired by relative-depth GS regularization.

This uses expected rendered depth, confidence masks and robust global/local
normalization. It is not a reproduction of DNGaussian's hard/soft renderer
or VGGS's anchor-refinement method.
"""
from pathlib import Path
import hashlib
import json

import numpy as np
import torch
import torch.nn.functional as F


def global_local_depth_loss(prediction, target, mask, patch_size=32):
    """Confidence-masked normalized depth discrepancy with finite flat-patch gradients."""
    if prediction.ndim != 2 or target.ndim != 2 or mask.shape != target.shape:
        raise ValueError("Depth and mask must be H,W tensors")
    if not torch.isfinite(prediction).all():
        raise FloatingPointError("Nonfinite rendered depth")
    pred = F.interpolate(prediction[None, None].float(), size=target.shape,
                         mode="bilinear", align_corners=False)[0, 0]
    weight = (mask.bool() & torch.isfinite(target) & (target > 0)).to(pred)
    if weight.sum() < 1:
        raise ValueError("Depth prior has no valid pixels")
    target = torch.where(weight > 0, target.to(pred), torch.zeros_like(pred))
    h, w = target.shape
    if h % patch_size or w % patch_size:
        raise ValueError("Depth target shape must be divisible by patch size")

    def global_statistics(value):
        mean = (value*weight).sum()/weight.sum()
        variance = ((value-mean).square()*weight).sum()/weight.sum()
        # Detached floors bound flat-image normalization without differentiating
        # through a zero square root. Ordinary nonflat depths remain close to
        # scale/shift invariant normalization.
        floor = torch.maximum(.05*variance.detach().sqrt(), .001*mean.detach().abs().clamp_min(.001))
        deviation = torch.sqrt(variance+floor.square())
        return mean, deviation, floor

    pred_mean, pred_std, pred_floor = global_statistics(pred)
    gt_mean, gt_std, gt_floor = global_statistics(target)
    global_error = F.smooth_l1_loss((pred-pred_mean)/pred_std,
                                  (target-gt_mean)/gt_std, reduction="none")
    global_loss = (global_error*weight).sum()/weight.sum()

    def patches(value):
        return value.unfold(0, patch_size, patch_size).unfold(1, patch_size, patch_size).reshape(-1, patch_size**2)

    weights = patches(weight)
    counts = weights.sum(-1, keepdim=True).clamp_min(1)
    valid = weights.mean(-1) >= .25

    def normalize_local(value, global_std, absolute_floor):
        values = patches(value)
        mean = (values*weights).sum(-1, keepdim=True)/counts
        variance = ((values-mean).square()*weights).sum(-1, keepdim=True)/counts
        floor = torch.maximum(.05*global_std.detach(), absolute_floor)
        return (values-mean)/torch.sqrt(variance+floor.square())

    local_pred = normalize_local(pred, pred_std, pred_floor)
    local_gt = normalize_local(target, gt_std, gt_floor)
    local_error = (F.smooth_l1_loss(local_pred, local_gt, reduction="none")*weights).sum(-1)/counts[:,0]
    local_loss = local_error[valid].mean() if valid.any() else pred.sum()*0
    total = .5*(global_loss+local_loss)
    if not torch.isfinite(total):
        raise FloatingPointError("Nonfinite normalized depth loss")
    return total, dict(depth_global=global_loss.detach(), depth_local=local_loss.detach(),
                       depth_valid_fraction=weight.mean().detach())


class DepthCache:
    """Training-only precomputed targets; GPU memoization is not checkpoint state."""

    def __init__(self, root):
        self.root = Path(root)
        self.index = json.loads((self.root / "index.json").read_text())
        if not self.index.get("training_only"):
            raise ValueError("Depth guide must declare training-only provenance")
        self.entries = self.index["entries"]
        self.loaded = {}

    def stems(self):
        return set(self.entries)

    def load(self, stem, device):
        key = (stem, str(device))
        if key not in self.loaded:
            entry = self.entries[stem]
            path = self.root / entry["npz"]
            if hashlib.sha256(path.read_bytes()).hexdigest() != entry["sha256"]:
                raise RuntimeError("Depth-cache target changed: " + stem)
            with np.load(path) as data:
                depth = torch.from_numpy(data["depth"].astype(np.float32)).to(device)
                mask = torch.from_numpy(data["mask"].astype(bool)).to(device)
            self.loaded[key] = depth, mask
        return self.loaded[key]
