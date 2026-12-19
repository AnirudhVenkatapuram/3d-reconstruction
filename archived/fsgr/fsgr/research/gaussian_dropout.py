"""Training-only opacity dropout with a private, step-addressed random stream.

This uses unscaled Bernoulli opacity masking, inspired by DropoutGS. It is
neither the full DropoutGS system nor DropGaussian's compensated schedule.
All arrays retain their native length and order; evaluation is an exact bypass.
"""
import math

import torch


def scheduled_probability(step, maximum=.1, warmup=1000, ramp=1000):
    if not math.isfinite(maximum) or not 0 <= maximum < 1 or warmup < 0 or ramp <= 0:
        raise ValueError("Invalid dropout probability or schedule")
    return maximum * min(1., max(0., (step - warmup) / ramp))


def mask_opacities(opacities, *, probability, seed, step, training):
    if not math.isfinite(probability) or not 0 <= probability < 1:
        raise ValueError("Dropout probability must be finite and in [0,1)")
    if not training or probability == 0:
        return opacities, None
    if opacities.ndim != 1:
        raise ValueError("Expected the native one-dimensional opacity vector")
    # A fresh local generator makes the mask independent of camera/clone/split
    # RNG and of diagnostic render call counts. No global seed is changed.
    generator = torch.Generator(device=opacities.device)
    generator.manual_seed((int(seed) * 1000003 + int(step) * 9176 + 701) % (2**63 - 1))
    keep = torch.rand(opacities.shape, device=opacities.device, generator=generator) >= probability
    return opacities * keep.to(opacities.dtype), keep
