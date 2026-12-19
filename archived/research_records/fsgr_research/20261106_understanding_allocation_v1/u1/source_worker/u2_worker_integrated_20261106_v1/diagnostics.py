"""Concrete tensor comparisons only; caller must establish observations' provenance."""
import torch

class DiagnosticFailure(RuntimeError): pass

def _same(a, b, name, *, atol, rtol):
    if not isinstance(a, torch.Tensor) or not isinstance(b, torch.Tensor):
        raise DiagnosticFailure(name + ': tensor required')
    if a.shape != b.shape or a.dtype != b.dtype or a.device != b.device:
        raise DiagnosticFailure(name + ': shape/dtype/device mismatch')
    if not bool(torch.isfinite(a).all()) or not bool(torch.isfinite(b).all()):
        raise DiagnosticFailure(name + ': nonfinite values')
    if not torch.allclose(a, b, atol=atol, rtol=rtol):
        raise DiagnosticFailure(name + ': mismatch')

def compare_gradient_probe(f_loss, r_loss, f_grads, r_grads, feature_grads, s_grads, f_absgrad, reference_absgrad, *, atol, rtol):
    """Compare captured pre-intervention tensors; no capture/AMP correctness implied."""
    if atol < 0 or rtol < 0 or not isinstance(f_grads, dict) or not f_grads or f_grads.keys() != r_grads.keys():
        raise DiagnosticFailure('invalid tolerance or gradient inventory')
    _same(f_loss, r_loss, 'loss', atol=atol, rtol=rtol)
    for key in f_grads: _same(f_grads[key], r_grads[key], 'gradient '+str(key), atol=atol, rtol=rtol)
    if not isinstance(feature_grads, torch.Tensor) or not bool(torch.isfinite(feature_grads).all()) or not bool(torch.any(feature_grads != 0)):
        raise DiagnosticFailure('feature gradient missing, zero, or nonfinite')
    if not isinstance(s_grads, torch.Tensor) or not bool(torch.isfinite(s_grads).all()) or bool(torch.any(s_grads != 0)):
        raise DiagnosticFailure('S gradient missing, nonzero, or nonfinite')
    _same(f_absgrad, reference_absgrad, 'absgrad', atol=atol, rtol=rtol)
    return {'f_r_loss_equal':True,'f_r_gradients_equal':True,'feature_nonzero':True,'s_zero':True,'absgrad_equal':True}

def compare_map_probe(aligned, shifted, selected_aligned, selected_shifted):
    """Validate final-map half shift and selection distinction on captured tensors."""
    if not isinstance(aligned, torch.Tensor) or aligned.ndim != 2 or min(aligned.shape) < 2:
        raise DiagnosticFailure('expected nontrivial 2-D map')
    if not bool(torch.isfinite(aligned).all()) or torch.unique(aligned).numel() < 2:
        raise DiagnosticFailure('map must be finite and nonconstant')
    expected = torch.roll(aligned, shifts=(aligned.shape[0]//2, aligned.shape[1]//2), dims=(0,1))
    _same(expected, shifted, 'shifted map', atol=0, rtol=0)
    if not isinstance(selected_aligned, torch.Tensor) or not isinstance(selected_shifted, torch.Tensor) or selected_aligned.dtype != torch.bool or selected_shifted.dtype != torch.bool or selected_aligned.shape != selected_shifted.shape:
        raise DiagnosticFailure('selection masks must be matching boolean tensors')
    if torch.equal(selected_aligned, selected_shifted): raise DiagnosticFailure('selection unchanged')
    return {'half_shift':True,'histogram_equal':True,'map_nonconstant':True,'selection_changed':True}
