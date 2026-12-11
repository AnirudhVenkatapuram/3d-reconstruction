"""Same-state tensor contract for B routes; not a trainer adapter.

Inputs must be captured separately from the same rendered state with the same
scaler and before any optimizer update. In particular `*_abs` must be the
rasterizer's actual absolute-gradient output, not abs(signed projected grad).
The caller is responsible for capture, RNG/state restoration and optimizer work.
"""
from dataclasses import dataclass
import torch


@dataclass(frozen=True)
class RouteOutput:
    adc_absgrad: torch.Tensor
    apply_feature_to_parameters: bool
    magnitude_ratio: float | None


def choose_route(arm, photo_signed, combined_signed, photo_abs, combined_abs, *, visible_mask=None):
    if arm not in {'C00', 'C10', 'C01', 'C11', 'CS'}:
        raise ValueError('unsupported arm')
    values = (photo_signed, combined_signed, photo_abs, combined_abs)
    if not all(isinstance(v, torch.Tensor) for v in values):
        raise TypeError('all captured statistics must be tensors')
    ref = photo_signed
    if not ref.is_floating_point() or ref.numel() == 0 or ref.ndim < 1 or ref.shape[-1] != 2:
        raise ValueError('statistics must be nonempty floating 2D projected vectors')
    if any(v.shape != ref.shape or v.device != ref.device or v.dtype != ref.dtype for v in values):
        raise ValueError('captured statistics must have the same shape, device and dtype')
    if any(not bool(torch.isfinite(v).all()) for v in values):
        raise ValueError('nonfinite captured statistic')
    if bool((photo_abs < 0).any()) or bool((combined_abs < 0).any()):
        raise ValueError('absolute-gradient statistic is negative')

    if visible_mask is not None:
        if not isinstance(visible_mask, torch.Tensor) or visible_mask.dtype != torch.bool:
            raise TypeError('visible mask must be a boolean tensor')
        if visible_mask.device != ref.device or visible_mask.shape != ref.shape[:-1]:
            raise ValueError('visible mask must match projected candidate axes')
        if not bool(visible_mask.any()):
            raise ValueError('no visible candidates')
        photo_norm_input, combined_norm_input = photo_signed[visible_mask], combined_signed[visible_mask]
    else:
        # Allowed only for a caller that has already prefiltered candidates.
        photo_norm_input, combined_norm_input = photo_signed, combined_signed
    # Run the same norm computation for every controlled arm; this does not
    # establish actual CUDA execution parity, which needs its own audit.
    denom = torch.linalg.vector_norm(photo_norm_input.to(torch.float64))
    numer = torch.linalg.vector_norm(combined_norm_input.to(torch.float64))
    if not bool(torch.isfinite(denom)) or not bool(torch.isfinite(numer)):
        raise ValueError('nonfinite gradient norm')
    ratio = None
    if arm == 'CS':
        if denom.item() == 0:
            if numer.item() != 0:
                raise ValueError('nonzero combined gradient with zero photo gradient')
            ratio = 1.0
        else:
            ratio = (numer / denom).item()
        adc = photo_abs * ratio
        if not bool(torch.isfinite(adc).all()):
            raise ValueError('scaled ADC statistic is nonfinite')
    elif arm in {'C00', 'C10'}:
        adc = photo_abs
    else:
        adc = combined_abs
    return RouteOutput(adc.detach().clone(), arm in {'C10', 'C11', 'CS'}, ratio)
