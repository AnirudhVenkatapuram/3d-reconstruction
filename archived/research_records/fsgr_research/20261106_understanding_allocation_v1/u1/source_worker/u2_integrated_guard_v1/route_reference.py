"""CPU-only reference for a photometric projected-gradient ADC intervention.

Not a Nerfstudio trainer patch. Call capture before the one ordinary scaled
backward, and apply after optimizer/scaler processing immediately before ADC.
"""
from dataclasses import dataclass
import torch

@dataclass(frozen=True)
class Capture:
    photo_scaled: torch.Tensor
    projected: torch.Tensor
    scale: float
    use_absgrad: bool


def capture(photo_loss, projected, scale, *, absgrad=False):
    if not isinstance(projected, torch.Tensor) or not projected.requires_grad or projected.is_leaf:
        raise ValueError('projected must be a gradient-bearing non-leaf tensor')
    if not isinstance(photo_loss, torch.Tensor) or photo_loss.numel() != 1 or not photo_loss.requires_grad:
        raise ValueError('photo loss must be differentiable and scalar')
    if not isinstance(scale,(int,float)) or isinstance(scale,bool) or not 0 < scale < float('inf'):
        raise ValueError('scale must be finite positive')
    old_grad = None if projected.grad is None else projected.grad.detach().clone()
    had_abs = hasattr(projected, 'absgrad')
    old_abs = getattr(projected, 'absgrad', None)
    try:
        if absgrad and had_abs: del projected.absgrad
        photo_grad, = torch.autograd.grad(photo_loss * scale, projected, retain_graph=True, allow_unused=False)
        if absgrad:
            photo_grad = getattr(projected, 'absgrad', None)
            if not isinstance(photo_grad, torch.Tensor) or photo_grad.shape != projected.shape:
                raise ValueError('absgrad callback did not produce an aligned tensor')
        if not torch.isfinite(photo_grad).all(): raise ValueError('nonfinite projected photo gradient')
        return Capture(photo_grad.detach().clone(), projected, float(scale), bool(absgrad))
    finally:
        # Retain-grad hooks can write intermediate .grad even for autograd.grad.
        projected.grad = old_grad
        if absgrad:
            if hasattr(projected, 'absgrad'): del projected.absgrad
            if had_abs: projected.absgrad = old_abs


def apply(captured, projected, route, *, absgrad=False):
    if route not in ('F','R','S') or not isinstance(captured,Capture) or bool(absgrad) != captured.use_absgrad:
        raise ValueError('unsupported route or ADC mode')
    if projected is not captured.projected:
        raise ValueError('wrong projected tensor')
    combined = getattr(projected, 'absgrad', None) if absgrad else projected.grad
    if not isinstance(combined,torch.Tensor) or combined.shape != captured.photo_scaled.shape or not torch.isfinite(combined).all():
        raise ValueError('missing or invalid combined ADC gradient')
    if route == 'R':
        if absgrad: projected.absgrad = captured.photo_scaled.clone()
        else: projected.grad = captured.photo_scaled.clone()
