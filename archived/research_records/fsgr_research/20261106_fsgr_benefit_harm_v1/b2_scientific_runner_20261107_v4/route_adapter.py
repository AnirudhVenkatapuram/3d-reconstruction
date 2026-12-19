"""Candidate same-state B-route adapter, NOT released for training.

Derived from the earlier U1 adapter; this version obtains both signed and
native rasterizer absolute statistics for photo and combined objectives. Every
arm executes the same two retained-graph backwards. Actual CUDA semantics,
scaler behavior and all state invariants still require a correctness gate.
"""
import types
import torch
from route_contract import choose_route


def capture(loss, projected, scale):
    if not isinstance(projected, torch.Tensor) or projected.is_leaf or not projected.requires_grad:
        raise ValueError('projected means must be a non-leaf requiring gradients')
    if (not isinstance(loss, torch.Tensor) or loss.numel() != 1 or not loss.requires_grad
            or not bool(torch.isfinite(loss).all())):
        raise ValueError('loss must be a finite differentiable scalar')
    if not 0 < scale < float('inf'):
        raise ValueError('invalid gradient scale')
    old_grad = None if projected.grad is None else projected.grad.detach().clone()
    had_abs = hasattr(projected, 'absgrad')
    old_abs = getattr(projected, 'absgrad', None)
    try:
        if had_abs:
            del projected.absgrad
        signed, = torch.autograd.grad(loss * scale, projected, retain_graph=True, allow_unused=False)
        absolute = getattr(projected, 'absgrad', None)
        if not isinstance(absolute, torch.Tensor) or absolute.shape != signed.shape:
            raise RuntimeError('rasterizer did not provide aligned absgrad')
        if not bool(torch.isfinite(signed).all()) or not bool(torch.isfinite(absolute).all()):
            raise RuntimeError('nonfinite gradient capture')
        return signed.detach().clone(), absolute.detach().clone()
    finally:
        projected.grad = old_grad
        if hasattr(projected, 'absgrad'):
            del projected.absgrad
        if had_abs:
            projected.absgrad = old_abs


class CandidateRouteAdapter:
    def __init__(self, trainer, arm, after_location, *, atol=0.0, rtol=0.0):
        if arm not in {'C00', 'C10', 'C01', 'C11', 'CS'}:
            raise ValueError('unsupported arm')
        if not 0 <= atol < float('inf') or not 0 <= rtol < float('inf'):
            raise ValueError('gradient tolerances must be finite and nonnegative')
        self.trainer, self.arm, self.after_location = trainer, arm, after_location
        self.atol, self.rtol = float(atol), float(rtol)
        self.pending = None
        self.installed = False

    def install(self):
        if self.installed:
            raise RuntimeError('already installed')
        t, m = self.trainer, self.trainer.pipeline.model
        groups = getattr(getattr(t, 'optimizers', None), 'parameters', None)
        if not isinstance(groups, dict) or not groups:
            raise RuntimeError('optimizer group inventory required')
        accumulation = t.gradient_accumulation_steps
        factory = getattr(accumulation, 'default_factory', None)
        default = factory() if callable(factory) else None
        if any(accumulation.get(group, default) != 1 for group in groups):
            raise RuntimeError('only single-step gradient accumulation supported')
        if not getattr(m.strategy, 'absgrad', False) or getattr(m.strategy, 'key_for_gradient', None) != 'means2d':
            raise RuntimeError('requires native means2d absgrad semantics')
        if not m.config.enable_perceptual_loss or not m.config.beta > 0:
            raise RuntimeError('live feature graph with positive beta required')
        found = [cb for cb in t.callbacks if getattr(cb.func, '__self__', None) is m
                 and getattr(cb.func, '__func__', None) is getattr(m.step_post_backward, '__func__', None)]
        if len(found) != 1:
            raise RuntimeError('expected exactly one native ADC callback')
        cb = found[0]
        if cb.where_to_run != [self.after_location] or cb.args or cb.kwargs or cb.iters is not None or cb.update_every_num_iters not in (None, 1):
            raise RuntimeError('unexpected ADC callback schedule')
        original_loss, original_callback = m.get_loss_dict, cb.func

        def loss_wrapper(model, outputs, batch, metrics_dict=None):
            if self.pending is not None:
                raise RuntimeError('unconsumed route capture')
            losses = original_loss(outputs, batch, metrics_dict)
            photo, feature = losses.get('main_loss'), losses.get('perceptual_vggt')
            if not isinstance(photo, torch.Tensor) or not isinstance(feature, torch.Tensor):
                raise RuntimeError('required loss missing')
            if feature.numel() != 1 or not feature.requires_grad or not bool(torch.isfinite(feature).all()):
                raise RuntimeError('invalid live feature loss')
            info = getattr(model, 'info', None)
            if not isinstance(info, dict) or 'means2d' not in info:
                raise RuntimeError('missing projected means')
            projected, scale = info['means2d'], float(t.grad_scaler.get_scale())
            photo_signed, photo_abs = capture(photo, projected, scale)
            combined_signed, combined_abs = capture(photo + feature, projected, scale)
            radii = info.get('radii')
            if not isinstance(radii, torch.Tensor) or radii.shape != photo_signed.shape[:-1]:
                raise RuntimeError('native visibility radii missing or incompatible')
            if not bool(torch.isfinite(radii).all()):
                raise RuntimeError('native visibility radii are nonfinite')
            selected = choose_route(self.arm, photo_signed, combined_signed, photo_abs, combined_abs,
                                    visible_mask=radii > 0)
            if not selected.apply_feature_to_parameters:
                losses['perceptual_vggt'] = feature * 0.0
            expected_normal_abs = combined_abs if selected.apply_feature_to_parameters else photo_abs
            self.pending = (model.step, scale, projected, selected, expected_normal_abs)
            return losses

        def adc_wrapper(step):
            if self.pending is None:
                raise RuntimeError('missing or already consumed route capture')
            captured_step, scale, projected, selected, expected_normal_abs = self.pending
            if captured_step != step or m.step != step or m.info.get('means2d') is not projected:
                raise RuntimeError('stale route capture')
            if float(t.grad_scaler.get_scale()) != scale:
                raise RuntimeError('gradient scaler changed after capture')
            normal_abs = getattr(projected, 'absgrad', None)
            if not isinstance(normal_abs, torch.Tensor) or normal_abs.shape != selected.adc_absgrad.shape:
                raise RuntimeError('native backward absgrad missing or incompatible')
            if not bool(torch.isfinite(normal_abs).all()) or not torch.allclose(
                    normal_abs, expected_normal_abs, atol=self.atol, rtol=self.rtol):
                raise RuntimeError('ordinary backward differs from captured objective; abort route')
            projected.absgrad = selected.adc_absgrad.clone()
            self.pending = None
            return original_callback(step=step)

        self._original_loss, self._original_callback, self._callback = original_loss, original_callback, cb
        m.get_loss_dict = types.MethodType(loss_wrapper, m)
        cb.func = adc_wrapper
        self.installed = True
        return self

    def uninstall(self):
        if not self.installed or self.pending is not None:
            raise RuntimeError('adapter not installed or has unconsumed capture')
        self.trainer.pipeline.model.get_loss_dict = self._original_loss
        self._callback.func = self._original_callback
        self.installed = False
