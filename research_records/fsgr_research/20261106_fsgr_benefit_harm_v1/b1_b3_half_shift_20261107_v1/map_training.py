"""B3 dynamic-priority binding candidate; NOT a trainer or GPU release."""
import types
import torch


def _index(value):
    if isinstance(value, torch.Tensor):
        if value.numel() != 1:
            raise RuntimeError('index must be scalar')
        value = value.item()
    if type(value) is not int:
        raise RuntimeError('index must be an integer')
    return value


def install_map_training(model, binding, condition, priority_fn, *,
                         geometry_guard, strategy_guard):
    """Install candidate hooks into a model after complete state restoration.

    Caller supplies a checked `TrainMapBinding`, the frozen production priority
    function, and fail-closed guards. The strategy guard must return True only
    when the correct active ADC strategy and coefficient are installed. The
    geometry guard must independently validate the full-frame image/camera and
    map transform for every batch; masks are handled here after the guard.

    Hook order matters: install the teacher/loss guard first, then install this
    outer wrapper. Do not install during the pre-intervention state probe.
    """
    if condition not in ('aligned', 'shifted'):
        raise ValueError('map-on condition must be aligned or shifted')
    if not callable(priority_fn) or not callable(geometry_guard) or not callable(strategy_guard):
        raise ValueError('priority and fail-closed guards are required')
    if strategy_guard(model) is not True:
        raise RuntimeError('growth strategy is not the frozen map-on strategy')
    if getattr(model, '_b3_map_binding_installed', False):
        raise RuntimeError('map wrapper already installed')
    original_outputs, original_loss = model.get_outputs, model.get_loss_dict
    state = {'pending': None, 'priority_steps': 0, 'ready': None,
             'adc_guard_installed': False}

    def get_outputs(self, camera):
        if self.training and state['adc_guard_installed'] and state['ready'] is not None:
            raise RuntimeError('previous map priority has not reached ADC')
        state['pending'] = None
        value = original_outputs(camera)
        if not self.training:
            return value
        if not isinstance(getattr(camera, 'metadata', None), dict) or 'cam_idx' not in camera.metadata:
            raise RuntimeError('camera index is missing')
        if not isinstance(value, dict) or 'rgb' not in value or 'background' not in value:
            raise RuntimeError('render outputs missing RGB/background')
        state['pending'] = (camera, _index(camera.metadata['cam_idx']), value)
        return value

    def get_loss_dict(self, outputs, batch, metrics_dict=None):
        if not self.training:
            state['pending'] = None
            return original_loss(outputs, batch, metrics_dict)
        pending = state['pending']
        state['pending'] = None
        if pending is None or pending[2] is not outputs:
            raise RuntimeError('loss has no matching current training render')
        camera, camera_idx, _ = pending
        if strategy_guard(self) is not True:
            raise RuntimeError('growth strategy changed')
        batch_idx = _index(batch.get('image_idx'))
        if geometry_guard(camera, outputs, batch) is not True:
            raise RuntimeError('camera/image/map geometry is not validated')
        if outputs['rgb'].ndim != 3 or outputs['rgb'].shape[-1] != 3:
            raise RuntimeError('expected H,W,3 training render')
        attention = binding.get_map(camera_index=camera_idx, batch_index=batch_idx,
                                    model_stem=getattr(self, '_last_stem', None),
                                    render_hw=tuple(outputs['rgb'].shape[:2]),
                                    condition=condition, device=outputs['rgb'].device,
                                    geometry_verified=True)
        # Original loss, including the independent live teacher guard, runs
        # first. The resulting map is a detached ADC policy, never an image loss.
        value = original_loss(outputs, batch, metrics_dict)
        with torch.no_grad():
            pred = outputs['rgb'].detach()
            gt = self.composite_with_background(self.get_gt_img(batch['image']), outputs['background'])
            if 'mask' in batch:
                mask = self._downscale_if_required(batch['mask']).to(pred)
                if tuple(mask.shape[:2]) != tuple(pred.shape[:2]):
                    raise RuntimeError('mask does not match actual rendering')
                gt, pred = gt * mask, pred * mask
            if pred.ndim != 3 or pred.shape[-1] != 3 or gt.shape != pred.shape:
                raise RuntimeError('composited fitting RGB dimensions differ')
            priority, diagnostics = priority_fn(attention, pred, gt,
                                                 mode='attention_error', patch_grid=(37, 37))
            if (not isinstance(priority, torch.Tensor) or priority.requires_grad or
                tuple(priority.shape) != tuple(pred.shape[:2]) or
                not torch.isfinite(priority).all()):
                raise RuntimeError('detached current-render priority is invalid')
            if not isinstance(diagnostics, dict):
                raise RuntimeError('missing priority diagnostics')
            if not isinstance(getattr(self, 'info', None), dict):
                raise RuntimeError('ADC renderer info is missing')
            self.info['saliency_map'] = priority
            if state['adc_guard_installed']:
                state['ready'] = (self.step, priority, priority.detach().clone())
        state['priority_steps'] += 1
        return value

    model.get_outputs = types.MethodType(get_outputs, model)
    model.get_loss_dict = types.MethodType(get_loss_dict, model)
    model._b3_map_binding_installed = True

    def uninstall():
        if state['adc_guard_installed'] or state['ready'] is not None:
            raise RuntimeError('uninstall ADC guard first and consume current map')
        model.get_outputs = original_outputs
        model.get_loss_dict = original_loss
        model._b3_map_binding_installed = False
        state['pending'] = None

    return state, uninstall


def install_map_adc_guard(model, state, route_adapter):
    """Wrap an installed route callback; verify the exact map just before ADC.

    Order: teacher guard -> map hook -> route adapter -> this guard. Cloning and
    exact equality detect replacement and in-place edits but have runtime/memory
    cost and require explicit GPU benchmarking and distributed-safety checks.
    """
    if not getattr(model, '_b3_map_binding_installed', False):
        raise RuntimeError('map training hook must be installed')
    if state['adc_guard_installed'] or state['ready'] is not None:
        raise RuntimeError('ADC guard already installed or pending map exists')
    if not route_adapter.installed or route_adapter.trainer.pipeline.model is not model:
        raise RuntimeError('expected installed route adapter on this model')
    callback = route_adapter._callback
    prior_callback = callback.func

    def guarded_adc(step):
        ready = state['ready']
        if ready is None:
            raise RuntimeError('map priority was not captured')
        captured_step, original, snapshot = ready
        current = model.info.get('saliency_map')
        if step != captured_step or model.step != captured_step:
            raise RuntimeError('stale map priority step')
        if current is not original or not torch.equal(current, snapshot):
            raise RuntimeError('map priority was replaced or mutated')
        result = prior_callback(step=step)
        state['ready'] = None
        return result

    callback.func = guarded_adc
    state['adc_guard_installed'] = True

    def uninstall():
        if state['ready'] is not None:
            raise RuntimeError('cannot uninstall with pending priority')
        if callback.func is not guarded_adc:
            raise RuntimeError('ADC callback was replaced')
        callback.func = prior_callback
        state['adc_guard_installed'] = False

    return uninstall
