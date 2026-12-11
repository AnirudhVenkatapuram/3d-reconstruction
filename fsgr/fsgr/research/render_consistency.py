"""Coupled full/dropout-render agreement; keep the native GT loss separate."""
import math
import torch


def render_consistency(full_rgb, dropped_rgb, similarity, *, ssim_weight=.2):
    if (full_rgb.ndim != 3 or full_rgb.shape[-1] != 3 or full_rgb.shape != dropped_rgb.shape
            or not math.isfinite(ssim_weight) or not 0 <= ssim_weight <= 1):
        raise ValueError("Expected matched H,W,3 images and SSIM weight in [0,1]")
    a=full_rgb.permute(2,0,1)[None]
    b=dropped_rgb.permute(2,0,1)[None]
    # Both branches remain differentiable, matching the inspected official
    # DropoutGS consistency route. Neither branch replaces the GT RGB loss.
    return (1-ssim_weight)*(full_rgb-dropped_rgb).abs().mean()+ssim_weight*(1-similarity(a,b))
