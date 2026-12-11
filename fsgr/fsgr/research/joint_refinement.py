"""Joint native-refinement trust gate; research implementation for frozen R3."""
import copy
import json
import math
from pathlib import Path
import types

import numpy as np
import torch

from fsgr.research.paired_state import rng_state, restore_rng, state_digest


class RefinementSnapshot:
    """Rollback native gsplat topology edits without copying immutable tensor data.

    Stock duplicate/split/remove replace parameters, state tensors and optimizer
    moment tensors. They mutate the moment *dictionaries*, so those are copied.
    This snapshot is valid only across those operations, never optimizer steps or
    in-place opacity/statistics resets. The exact native source is pinned by R3.
    """
    def __init__(self, params, optimizers, state):
        self.params = dict(params)
        self.state = dict(state)
        self.optimizers = {
            name: dict(states={p: dict(s) for p, s in opt.state.items()},
                       groups=[list(g['params']) for g in opt.param_groups])
            for name, opt in optimizers.items()
        }
        self.rng = rng_state()

    def restore(self, params, optimizers, state):
        for name, parameter in self.params.items():
            params[name] = parameter
        state.clear()
        state.update(self.state)
        for name, saved in self.optimizers.items():
            optimizer = optimizers[name]
            optimizer.state.clear()
            optimizer.state.update({p: dict(s) for p, s in saved['states'].items()})
            for group, parameters in zip(optimizer.param_groups, saved['groups']):
                group['params'] = list(parameters)
        restore_rng(self.rng)


def refinement_digest(params, optimizers, state):
    return state_digest(dict(params=dict(params), strategy=state, rng=rng_state(),
                             optimizers={n: o.state_dict() for n, o in optimizers.items()}))


def trust_decision(before, after, targets, threshold=.25, epsilon=1e-6):
    if threshold < 0 or math.isnan(threshold) or epsilon <= 0:
        raise ValueError('Invalid trust-region constants')
    if not (len(before) == len(after) == len(targets) == 2):
        raise ValueError('Exactly two fitting-view anchors required')
    errors, changes = [], []
    for first, second, target in zip(before, after, targets):
        if first.shape != second.shape or first.shape != target.shape:
            raise ValueError('Preview/target shape mismatch')
        if not all(bool(torch.isfinite(x).all()) for x in [first, second, target]):
            raise FloatingPointError('Nonfinite refinement preview')
        errors.append(float((first - target).abs().mean()))
        changes.append(float((second - first).abs().mean()))
    ratios = [d / max(e, epsilon) for d, e in zip(changes, errors)]
    return max(ratios) <= threshold, dict(errors=errors, changes=changes,
                                         ratios=ratios, maximum_ratio=max(ratios))


def anchor_pairs(centers):
    centers = np.asarray(centers, dtype=np.float64)
    if centers.ndim != 2 or centers.shape[1] != 3 or len(centers) < 2:
        raise ValueError('Need at least two fitting cameras')
    if not np.isfinite(centers).all():
        raise ValueError('Invalid fitting camera centers')
    differences = centers[:, None, :] - centers[None, :, :]
    distances = np.sum(differences**2, axis=-1)
    np.fill_diagonal(distances, -np.inf)
    return np.argmax(distances, axis=1)


@torch.no_grad()
def preview(model, camera):
    """Use native rendering without training callbacks, keeping train resolution."""
    from nerfstudio.models.splatfacto import SplatfactoModel
    if (model.config.background_color != 'black' or model.config.use_bilateral_grid
            or model.config.camera_optimizer.mode != 'off' or model.crop_box is not None):
        raise RuntimeError('R3 preview requires the frozen black/fixed-camera native setup')
    factor = model._get_downscale_factor()
    saved_training = model.training
    saved_info = model.info
    saved_size = model.last_size
    had_factor = '_get_downscale_factor' in vars(model)
    saved_factor = vars(model).get('_get_downscale_factor')
    try:
        model.training = False
        model._get_downscale_factor = lambda: factor
        value = SplatfactoModel.get_outputs(model, copy.deepcopy(camera))['rgb']
        return value.detach()
    finally:
        model.training = saved_training
        model.info = saved_info
        model.last_size = saved_size
        if had_factor:
            model._get_downscale_factor = saved_factor
        else:
            del model._get_downscale_factor


class JointRefinementGate:
    def __init__(self, model, datamanager, output, threshold=.25, prove=False):
        self.model, self.dm, self.threshold = model, datamanager, threshold
        self.output = Path(output)
        self.events = []
        self.prove = prove
        self.proof = None
        self.pending = None
        centers = datamanager.train_cameras.camera_to_worlds[:, :3, 3].detach().cpu().numpy()
        self.farthest = anchor_pairs(centers)
        self.original_grow = model.strategy._grow_gs
        self.original_prune = model.strategy._prune_gs

    def images(self, step):
        model, dm = self.model, self.dm
        index = (37 * (step // model.strategy.refine_every)) % len(self.farthest)
        indices = [index, int(self.farthest[index])]
        cameras, images, targets = [], [], []
        for i in indices:
            camera = dm.train_cameras[i:i+1].to(model.device)
            rgb = preview(model, camera)
            data = dm.cached_train[i]
            target = model.get_gt_img(data['image'])
            target = model.composite_with_background(target, torch.zeros(3, device=model.device))
            if 'mask' in data:
                mask = model._downscale_if_required(data['mask']).to(rgb)
                target, rgb = target * mask, rgb * mask
            cameras.append(camera)
            images.append(rgb)
            targets.append(target)
        return indices, cameras, images, targets

    @torch.no_grad()
    def grow(self, strategy, params, optimizers, state, step):
        if self.pending is not None:
            raise RuntimeError('Unconsumed native prune result')
        model = self.model
        before_count = len(params['means'])
        queue = list(self.dm.train_unseen_cameras)
        snapshot = RefinementSnapshot(params, optimizers, state)
        initial_digest = refinement_digest(params, optimizers, state) if self.prove and self.proof is None else None
        indices, cameras, images, targets = self.images(step)
        if self.prove and state_digest(rng_state()) != state_digest(snapshot.rng):
            raise RuntimeError('Preview consumed RNG')
        model._joint_preview = True
        try:
            growth = self.original_grow(params, optimizers, state, step)
            pruned = self.original_prune(params, optimizers, state, step)
            if initial_digest is not None:
                proposed_digest = refinement_digest(params, optimizers, state)
                snapshot.restore(params, optimizers, state)
                if refinement_digest(params, optimizers, state) != initial_digest:
                    raise RuntimeError('Native transaction rollback mismatch')
                again = self.original_grow(params, optimizers, state, step)
                again_pruned = self.original_prune(params, optimizers, state, step)
                if (again != growth or again_pruned != pruned
                        or refinement_digest(params, optimizers, state) != proposed_digest):
                    raise RuntimeError('Within-state native refine replay mismatch')
                self.proof = dict(native_operation_identity=True, forced_rollback_exact=True,
                                  optimizer_bindings_moments_strategy_rng_restored=True)
            proposal_rng = state_digest(rng_state()) if self.prove else None
            after = [preview(model, camera) for camera in cameras]
            if self.prove and state_digest(rng_state()) != proposal_rng:
                raise RuntimeError('Post-proposal preview consumed RNG')
            # Masks define the same fitting pixels for before, after and target.
            for k, i in enumerate(indices):
                if 'mask' in self.dm.cached_train[i]:
                    mask = model._downscale_if_required(self.dm.cached_train[i]['mask']).to(after[k])
                    after[k] = after[k] * mask
            accepted, diagnostic = trust_decision(images, after, targets, self.threshold)
            proposed_count = len(params['means'])
            if not accepted:
                snapshot.restore(params, optimizers, state)
            self.pending = int(pruned) if accepted else 0
            if list(self.dm.train_unseen_cameras) != queue:
                raise RuntimeError('Preview consumed the fitting-camera queue')
            record = dict(step=step, anchors=indices, accepted=accepted,
                          before=before_count, proposed=proposed_count, after=len(params['means']),
                          proposed_duplicate=int(growth[0]), proposed_split=int(growth[1]),
                          proposed_remove=int(pruned), threshold=None if math.isinf(self.threshold) else self.threshold,
                          **diagnostic)
            self.events.append(record)
            with (self.output/'joint_refinement_events.jsonl').open('a') as stream:
                stream.write(json.dumps(record, allow_nan=False)+'\n')
            return growth if accepted else (0, 0)
        finally:
            model._joint_preview = False

    def prune(self, strategy, params, optimizers, state, step):
        if self.pending is None:
            raise RuntimeError('Missing joint refinement result')
        result, self.pending = self.pending, None
        return result

    def install(self):
        gate = self
        def grow(strategy, params, optimizers, state, step):
            return gate.grow(strategy, params, optimizers, state, step)
        def prune(strategy, params, optimizers, state, step):
            return gate.prune(strategy, params, optimizers, state, step)
        self.model.strategy._grow_gs = types.MethodType(grow, self.model.strategy)
        self.model.strategy._prune_gs = types.MethodType(prune, self.model.strategy)
        return self
