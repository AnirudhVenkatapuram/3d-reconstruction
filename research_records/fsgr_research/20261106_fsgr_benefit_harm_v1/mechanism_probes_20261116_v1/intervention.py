"""Prospective growth-threshold interventions; frozen historical sources untouched."""
import hashlib
import torch

POLICIES = ('aligned', 'permuted', 'uniform', 'error_only')

def threshold_options(aligned, error, observed, seed):
    if not bool(observed.any()):
        raise RuntimeError('no observed Gaussians at refinement')
    ids = observed.nonzero().flatten()
    a = aligned[ids]
    if not bool(torch.isfinite(a).all()) or not bool((a > 0).all()):
        raise RuntimeError('invalid reference thresholds')
    gen = torch.Generator(device='cpu').manual_seed(seed)
    permutation = torch.randperm(len(ids), generator=gen).to(ids.device)
    permuted = aligned.clone(); permuted[ids] = a[permutation]
    uniform = aligned.clone(); uniform[ids] = a.mean()
    error_only = aligned.clone()
    error_only[ids] = error[ids] * (a.mean() / error[ids].mean())
    result = dict(aligned=aligned, permuted=permuted, uniform=uniform,
                  error_only=error_only)
    for value in result.values():
        if not torch.allclose(value[ids].mean(), a.mean(), atol=1e-12, rtol=1e-5):
            raise RuntimeError('mean threshold not preserved')
        if not torch.equal(value[~observed], aligned[~observed]):
            raise RuntimeError('unobserved threshold changed')
    if not torch.equal(permuted[ids].sort().values, a.sort().values):
        raise RuntimeError('permutation changed threshold histogram')
    return result

def install(policy, task, emit):
    import attention_priority as priority
    import feature_steered_strategy as historical
    original_priority = priority.attention_error_priority
    original_factory = historical.make_feature_steered_strategy
    pending = {}

    def maps(attention, rgb, gt, **kwargs):
        aligned, diag = original_priority(attention, rgb, gt, **kwargs)
        error, _ = original_priority(attention, rgb, gt,
                                     **dict(kwargs, mode='error_only'))
        pending['error'] = error.detach()
        return aligned, diag
    priority.attention_error_priority = maps

    def factory(**kwargs):
        base = original_factory(**kwargs)
        class Controlled(type(base)):
            def _update_state(self, params, state, info, packed=False):
                super()._update_state(params, state, info, packed=packed)
                if state.get('error_sum') is None:
                    state['error_sum'] = torch.zeros_like(state['saliency_sum'])
                    state['error_count'] = torch.zeros_like(state['saliency_count'])
                if packed:
                    ids, xy = info['gaussian_ids'], info['means2d']
                else:
                    selected = info['radii'] > 0
                    ids = torch.where(selected)[1]; xy = info['means2d'][selected]
                if ids.numel():
                    error = historical.sample_saliency_at_means2d(
                        pending['error'], xy.detach(), int(info['width']), int(info['height']))
                    state['error_sum'].index_add_(0, ids, error.to(state['error_sum']))
                    state['error_count'].index_add_(0, ids, torch.ones_like(error).to(state['error_count']))

            @torch.no_grad()
            def _grow_gs(self, params, optimizers, state, step):
                original_threshold = historical.modulated_grow_threshold
                def intervene(*args, **kw):
                    aligned = original_threshold(*args, **kw)
                    error = original_threshold(base_thresh=self.grow_grad2d,
                        saliency_sum=state['error_sum'], count=state['error_count'],
                        saliency_lambda=self.saliency_lambda)
                    observed = state['saliency_count'] > 0
                    key = f"priority-null-v1:{task['capture']}:{task['seed']}:{step}"
                    seed = int(hashlib.sha256(key.encode()).hexdigest()[:15], 16)
                    options = threshold_options(aligned, error, observed, seed)
                    grads = state['grad2d'] / state['count'].clamp_min(1)
                    import os
                    from pathlib import Path
                    target=Path(os.environ['MECHANISM_OUTPUT'])/('growth_state_'+str(step)+'.pt')
                    if target.exists():raise RuntimeError('snapshot exists')
                    torch.save(dict(step=step,grad2d=grads.detach().cpu(),observed=observed.cpu(),thresholds={k:v.detach().cpu() for k,v in options.items()},saliency_sum=state['saliency_sum'].detach().cpu(),saliency_count=state['saliency_count'].detach().cpu()),target)
                    reference = grads > aligned
                    stats = {}
                    for name, threshold in options.items():
                        mask = grads > threshold
                        stats[name] = {'threshold_mean': float(threshold[observed].mean()),
                            'threshold_std': float(threshold[observed].std(unbiased=False)),
                            'gradient_candidates': int(mask.sum()),
                            'candidate_difference_from_aligned': int((mask != reference).sum())}
                    emit({'event':'THRESHOLD_INTERVENTION','step':step,'policy':policy,
                          'observed':int(observed.sum()),'options':stats})
                    return options[policy]
                historical.modulated_grow_threshold = intervene
                try:
                    return super()._grow_gs(params, optimizers, state, step)
                finally:
                    historical.modulated_grow_threshold = original_threshold

            def step_post_backward(self, params, optimizers, state, step, info, packed=False):
                super().step_post_backward(params, optimizers, state, step, info, packed=packed)
                if (step < self.refine_stop_iter and step > self.refine_start_iter
                    and step % self.refine_every == 0
                    and step % self.reset_every >= self.pause_refine_after_reset):
                    for key in ('error_sum', 'error_count'):
                        if isinstance(state.get(key), torch.Tensor): state[key].zero_()
        return Controlled(**kwargs)
    historical.make_feature_steered_strategy = factory
