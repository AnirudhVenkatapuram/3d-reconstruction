"""Explicit opacity and footprint adaptation with anchored centers and colors."""
from __future__ import annotations

import copy
import json
import time
from pathlib import Path

import torch

from fsgr.research.rendering import FrozenRenderer


class FootprintBank(torch.nn.Module):
    def __init__(self, count: int, dimensions: int):
        super().__init__()
        if count <= 0 or dimensions not in (2, 4, 8):
            raise ValueError('Footprint requires positive count and 2, 4 or 8 dimensions')
        self.count = count
        self.dimensions = dimensions
        self.opacity_offset = torch.nn.Parameter(torch.zeros(count, 1))
        self.log_scale_offset = torch.nn.Parameter(torch.zeros(count, 1 if dimensions == 2 else 3))
        self.quaternion_offset = torch.nn.Parameter(torch.zeros(count, 4)) if dimensions == 8 else None

    def transform(self, log_scales, opacity_logits, quats):
        if log_scales.shape != (self.count, 3) or opacity_logits.shape != (self.count, 1) or quats.shape != (self.count, 4):
            raise ValueError('Footprint base topology mismatch')
        # A scalar log-scale offset preserves all three axis ratios. Four
        # dimensions permit independent axis changes; eight also rotate.
        scales = (log_scales + self.log_scale_offset).exp()
        opacity = (opacity_logits + self.opacity_offset).sigmoid().squeeze(-1)
        rotation = quats if self.quaternion_offset is None else quats + self.quaternion_offset
        return scales, opacity, rotation

    def export(self):
        return {'kind': 'anchored_footprint_v1', 'dimensions': self.dimensions, 'gaussians': self.count,
                'state': {key: value.detach().cpu().clone() for key, value in self.state_dict().items()}}

    @classmethod
    def from_export(cls, state):
        if state['kind'] != 'anchored_footprint_v1':
            raise ValueError('Unknown footprint representation')
        bank = cls(state['gaussians'], state['dimensions']).to(dtype=state['state']['opacity_offset'].dtype)
        bank.load_state_dict(state['state'], strict=True)
        return bank


class FootprintRenderer(FrozenRenderer):
    def __init__(self, model, footprint):
        super().__init__(model)
        self.footprint = footprint
        self.register_buffer('base_log_scales', model.scales.detach())
        self.register_buffer('base_opacity_logits', model.opacities.detach())
        self.absgrad = model.config.use_absgrad
        self.training_depth = model.config.output_depth_during_training

    def geometry(self):
        scales, opacity, quats = self.footprint.transform(self.base_log_scales, self.base_opacity_logits, self.quats)
        return self.means, quats, scales, opacity

    def forward(self, camera, bank=None, dense_delta=None):
        from gsplat import rasterization
        from nerfstudio.models.splatfacto import get_viewmat
        if bank is not None or dense_delta is not None:
            raise ValueError('Footprint renderer uses its own geometry bank')
        means, quats, scales, opacity = self.geometry()
        # Use native SH evaluation inside rasterization. Precomputing colors
        # from camera_to_worlds introduces tiny direction-rounding differences
        # from native inverse-view-matrix directions. Those can switch L1
        # subgradients even when pixels agree to a few float32 ULPs.
        render, alpha, _ = rasterization(means=means, quats=quats, scales=scales,
            opacities=opacity, colors=self.sh, sh_degree=self.degree,
            viewmats=get_viewmat(camera.camera_to_worlds),
            Ks=camera.get_intrinsics_matrices().to(means.device),
            width=int(camera.width.item()), height=int(camera.height.item()),
            packed=False, near_plane=.01, far_plane=1e10,
            render_mode='RGB+ED' if self.training_depth or not self.training else 'RGB',
            sparse_grad=False, absgrad=self.absgrad, rasterize_mode=self.mode)
        return (render[..., :3] + (1-alpha)*self.background).clamp(0, 1)[0]


def native_loss(model, rgb, batch, background):
    losses = model.get_loss_dict({'rgb': rgb, 'background': background}, batch)
    return sum(losses.values())


def load_identity_adam_state(optimizer, saved_optimizers):
    """Transfer Adam through an additive, identity-Jacobian reparameterization.

    This applies to independent log-scales/logits/quaternion offsets. Tying
    three scales into one scalar changes coordinates and is rejected; simply
    averaging Adam second moments would not preserve the native update.
    """
    loaded = []
    for group in optimizer.param_groups:
        name = group['name']
        saved = saved_optimizers[name]
        if len(group['params']) != 1 or len(saved['param_groups']) != 1:
            raise ValueError('Identity transfer requires one parameter per group')
        original = saved['param_groups'][0]
        if len(original['params']) != 1:
            raise ValueError('Identity transfer requires one saved parameter')
        for key in ['lr', 'eps', 'betas', 'weight_decay', 'amsgrad', 'maximize', 'capturable', 'differentiable']:
            if original.get(key, group[key]) != group[key]:
                raise ValueError(f'Adam option mismatch: {name}.{key}')
        if group['capturable'] or group['differentiable'] or group['amsgrad']:
            raise ValueError('Identity pilot requires ordinary Adam')
        parameter = group['params'][0]
        state = saved['state'][original['params'][0]]
        for key in ['exp_avg', 'exp_avg_sq']:
            if state[key].shape != parameter.shape or state[key].dtype != parameter.dtype:
                raise ValueError('Adam transfer requires identity-shaped coordinates and dtype')
        optimizer.state[parameter] = {
            'step': torch.as_tensor(state['step'], device='cpu').clone(),
            'exp_avg': state['exp_avg'].detach().to(parameter.device).clone(),
            'exp_avg_sq': state['exp_avg_sq'].detach().to(parameter.device).clone()}
        loaded.append(name)
    return loaded


def gradient_preflight(model, renderer, camera, batch):
    """Check render/loss/Jacobian parity against native coordinate gradients."""
    names = ['opacities', 'scales'] + (['quats'] if renderer.footprint.dimensions == 8 else [])
    parameters = [model.gauss_params[name] for name in names]
    for parameter in parameters:
        parameter.requires_grad_(True)
    native = model.get_outputs(camera)['rgb']
    custom = renderer(camera)
    pixel_error = float((native - custom).abs().max())
    a = native_loss(model, native, batch, renderer.background)
    b = native_loss(model, custom, batch, renderer.background)
    loss_error = abs(float(a) - float(b))
    image_gradient = torch.autograd.grad(a, native, retain_graph=True)[0].detach()
    original_gradients = torch.autograd.grad(a, parameters)
    adapted = [renderer.footprint.opacity_offset, renderer.footprint.log_scale_offset]
    if renderer.footprint.quaternion_offset is not None:
        adapted.append(renderer.footprint.quaternion_offset)
    loss_gradients = torch.autograd.grad(b, adapted, retain_graph=True)
    adapted_gradients = torch.autograd.grad(custom, adapted, grad_outputs=image_gradient)
    stats = {}
    for name, expected, actual, loss_gradient in zip(names, original_gradients, adapted_gradients, loss_gradients):
        if name == 'scales' and renderer.footprint.dimensions == 2:
            expected = expected.sum(-1, keepdim=True)
        norm = expected.norm().clamp_min(1e-20)
        relative_error = float((expected - actual).norm() / norm)
        loss_relative_error = float((expected-loss_gradient).norm()/norm)
        stats[name] = {'relative_gradient_error': relative_error,
                      'relative_loss_gradient_error': loss_relative_error,
                      'native_gradient_norm': float(norm)}
        if max(relative_error, loss_relative_error) > 1e-3:
            raise RuntimeError(f'Footprint gradient mismatch for {name}: {stats[name]}')
    for parameter in parameters:
        parameter.requires_grad_(False)
    if pixel_error > 5e-5 or loss_error > 1e-6:
        raise RuntimeError('Footprint initial render/loss does not match native')
    return {'maximum_rgb_error': pixel_error, 'loss_error': loss_error, 'gradient_parity': stats}


def run_footprint(spec, out, variant):
    import yaml
    from fsgr.research.controls import camera_indices, gaussian_hashes
    from fsgr.research.pilot import setup, train_view, save, evaluate

    pipeline, model, reference, checkpoint = setup(spec)
    config = yaml.load(Path(spec['config']).read_text(), Loader=yaml.Loader)
    if model.config.use_scale_regularization or config.mixed_precision or config.use_grad_scaler:
        raise ValueError('This matched pilot requires no scale regularizer, AMP or gradient scaling')
    model.requires_grad_(False)
    before = gaussian_hashes(model)
    dimensions = spec['variants'][variant]['dimensions']
    bank = FootprintBank(len(model.means), dimensions).cuda()
    renderer = FootprintRenderer(model, bank).cuda().eval()
    camera, gt, _ = train_view(pipeline, 0)
    batch = dict(pipeline.datamanager.cached_train[0]); batch['image'] = gt
    preflight = gradient_preflight(model, renderer, camera, batch)
    save(out/'preflight.json', preflight)
    renderer.train()

    groups = []
    for parameter, name in [(bank.opacity_offset, 'opacities'), (bank.log_scale_offset, 'scales'),
                            (bank.quaternion_offset, 'quats')]:
        if parameter is None:
            continue
        options = config.optimizers[name]
        optimizer = options['optimizer']
        if options['scheduler'] is not None or optimizer.weight_decay != 0 or optimizer.max_norm is not None:
            raise ValueError('This pilot requires constant LR, zero weight decay and no gradient clipping')
        groups.append({'params': [parameter], 'lr': optimizer.lr, 'eps': optimizer.eps, 'name': name})
    optimizer = torch.optim.Adam(groups)
    preserve_history = spec['variants'][variant].get('preserve_adam', False)
    if preserve_history:
        if dimensions == 2:
            raise ValueError('Scalar tied scales do not have an identity Adam-state mapping')
        saved = torch.load(spec['checkpoint'], map_location='cpu', mmap=True, weights_only=False)
        if saved['step'] != 29999 or Path(checkpoint).resolve() != Path(spec['checkpoint']).resolve():
            raise ValueError('Adam history must come from the exact frozen base checkpoint')
        loaded_groups = load_identity_adam_state(optimizer, saved['optimizers'])
        del saved
    else:
        loaded_groups = []
    initial_steps = {group['name']: float(optimizer.state[group['params'][0]].get('step', 0))
                     for group in optimizer.param_groups}
    if preserve_history and any(value != 30000 for value in initial_steps.values()):
        raise RuntimeError('Unexpected pretrained Adam counter')
    log = []; iteration_seconds = []
    torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()
    for step, index in enumerate(camera_indices(len(pipeline.datamanager.train_dataset), spec['seed'], spec['steps'])):
        torch.cuda.synchronize(); iteration_start = time.perf_counter()
        camera, gt, stem = train_view(pipeline, index)
        batch = dict(pipeline.datamanager.cached_train[index]); batch['image'] = gt
        optimizer.zero_grad(set_to_none=True)
        rgb = renderer(camera)
        loss = native_loss(model, rgb, batch, renderer.background)
        loss.backward(); optimizer.step()
        torch.cuda.synchronize(); iteration_seconds.append(time.perf_counter() - iteration_start)
        if step % 20 == 0 or step == spec['steps'] - 1:
            record = {'step': step, 'stem': stem, 'loss': float(loss),
                      'elapsed_iteration_seconds': sum(iteration_seconds)}
            log.append(record); print(json.dumps(record), flush=True)
        del rgb, loss
    torch.cuda.synchronize(); wall_seconds = time.perf_counter() - started
    peak = torch.cuda.max_memory_allocated()
    for parameter in bank.parameters():
        if not torch.isfinite(parameter).all():
            raise RuntimeError('Nonfinite footprint parameters')
    with torch.no_grad():
        _, quats, scales, opacity = renderer.geometry()
        if not torch.isfinite(scales).all() or not (scales > 0).all() or not torch.isfinite(quats).all():
            raise RuntimeError('Invalid footprint geometry')
        if not torch.isfinite(opacity).all():
            raise RuntimeError('Invalid footprint opacity')
    after = gaussian_hashes(model)
    if before != after:
        raise RuntimeError('Footprint adapter changed its frozen base')
    state = bank.export(); state['base_checkpoint'] = checkpoint
    torch.save(state, out/'footprint.pt')
    renderer.eval()
    # Reload the actual file, then check rendering so the saved representation
    # is sufficient for deployment rather than just an in-memory artifact.
    loaded = torch.load(out/'footprint.pt', map_location='cpu', weights_only=False)
    restored = FootprintRenderer(model, FootprintBank.from_export(loaded).cuda()).cuda().eval()
    with torch.no_grad():
        camera, _, _ = train_view(pipeline, 0)
        reload_error = float((renderer(camera) - restored(camera)).abs().max())
    if reload_error > 1e-6:
        raise RuntimeError('Exported footprint does not reproduce its render')
    del restored
    steps = {group['name']: float(optimizer.state[group['params'][0]]['step']) for group in optimizer.param_groups}
    if any(value != initial_steps[name]+spec['steps'] for name, value in steps.items()):
        raise RuntimeError('Footprint Adam did not execute every update')
    save(out/'training.json', {'seconds': sum(iteration_seconds), 'training_wall_seconds': wall_seconds,
        'trainable_parameters': sum(p.numel() for p in bank.parameters()), 'dimensions_per_gaussian': dimensions,
        'total_gaussians': bank.count, 'peak_cuda_bytes': peak, 'cuda_device': torch.cuda.get_device_name(),
        'adapter_file_bytes': (out/'footprint.pt').stat().st_size, 'log': log, 'spec': spec, 'variant': variant,
        'initial_preflight': preflight, 'export_render_error': reload_error,
        'frozen_model_hashes_before': before, 'frozen_model_hashes_after': after,
        'optimizer_steps': steps, 'initial_optimizer_steps': initial_steps,
        'restarted_adam': not preserve_history, 'loaded_optimizer_groups': loaded_groups,
        'optimizer_history_checkpoint': spec['checkpoint'] if preserve_history else None,
        'learning_rates': {group['name']: group['lr'] for group in optimizer.param_groups},
        'timing_note': 'seconds sums synchronized adaptation iterations; wall includes loop logging, excludes preflight and export.',
        'deployment_model_note': 'Additional footprint offsets on a frozen base; active-parameter savings are not full-scene compression.'})
    evaluated = copy.deepcopy(spec); evaluated['adapter_steps'] = spec['steps']
    for split in ['val', 'test']:
        evaluate(pipeline, model, renderer, None, out, evaluated, split, reference_renderer=reference)
