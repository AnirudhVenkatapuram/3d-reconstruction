"""Choose growth locations while preserving native counts in the current state.

The native clone count and the native number of nonmandatory splits are fixed
before ranking. Screen-size-forced splits stay mandatory. This is not an exact
final-population match between independently optimized models.
"""
import torch


@torch.no_grad()
def growth_masks(grads, small, forced, saliency, *, threshold, strength):
    if not 0 <= strength < 1 or threshold <= 0:
        raise ValueError("Require positive threshold and strength in [0,1)")
    if (grads.ndim != 1 or small.shape != grads.shape or forced.shape != grads.shape
            or saliency.shape != grads.shape or small.dtype != torch.bool or forced.dtype != torch.bool):
        raise ValueError("Expected aligned per-Gaussian vectors and boolean masks")
    if (not torch.isfinite(grads).all() or not torch.isfinite(saliency).all()
            or (grads < 0).any() or (saliency < 0).any() or (saliency > 1).any()):
        raise ValueError("Gradients must be finite nonnegative; priorities must be in [0,1]")
    high = grads > threshold
    native_duplicate = high & small
    native_split = (high & ~small) | forced
    # An uninformative guide must preserve the masks, including boundary ties.
    if not len(grads) or strength == 0 or bool((saliency == saliency[0]).all()):
        duplicate, split = native_duplicate.clone(), native_split.clone()
    else:
        scores = grads * (1 + strength * (2 * saliency - 1))

        def choose(eligible, count):
            selected = torch.zeros_like(eligible)
            ids = torch.where(eligible)[0]
            count = int(count)
            if count == len(ids):
                return eligible.clone()
            if count:
                keep = torch.topk(scores[ids], count, sorted=False).indices
                selected[ids[keep]] = True
            return selected

        duplicate = choose(small, native_duplicate.sum())
        eligible = ~small & ~forced
        split = forced | choose(eligible, (native_split & ~forced).sum())
    audit = dict(native_duplicate=int(native_duplicate.sum()), selected_duplicate=int(duplicate.sum()),
                 native_split=int(native_split.sum()), selected_split=int(split.sum()),
                 forced_split=int(forced.sum()),
                 changed_duplicate=int((native_duplicate ^ duplicate).sum()),
                 changed_split=int((native_split ^ split).sum()),
                 matches_native_current_state_counts=True,
                 matches_other_run_final_population=False)
    if audit["native_duplicate"] != audit["selected_duplicate"] or audit["native_split"] != audit["selected_split"]:
        raise RuntimeError("Growth allocation changed the native current-state quota")
    if not bool((split | ~forced).all()):
        raise RuntimeError("A mandatory native screen split was removed")
    return duplicate, split, audit


@torch.no_grad()
def apply_growth(strategy, params, optimizers, state, step, *, strength, uniform, events):
    from gsplat.strategy.ops import duplicate, split
    grads = state["grad2d"] / state["count"].clamp_min(1)
    small = torch.exp(params["scales"]).max(dim=-1).values <= strategy.grow_scale3d * state["scene_scale"]
    forced = (state["radii"] > strategy.grow_scale2d if step < strategy.refine_scale2d_stop_iter
              else torch.zeros_like(small))
    if uniform or state.get("saliency_sum") is None:
        saliency = torch.full_like(grads, .5)
    else:
        count = state["saliency_count"]
        saliency = torch.where(count > 0, state["saliency_sum"] / count.clamp_min(1), .5).clamp(0, 1)
    clone, divide, audit = growth_masks(grads, small, forced, saliency,
                                       threshold=strategy.grow_grad2d, strength=strength)
    audit.update(step=step, strength=strength, uniform_per_gaussian=uniform, before=len(grads))
    n_clone, n_split = int(clone.sum()), int(divide.sum())
    if n_clone:
        duplicate(params=params, optimizers=optimizers, state=state, mask=clone)
    divide = torch.cat([divide, torch.zeros(n_clone, dtype=torch.bool, device=divide.device)])
    if n_split:
        split(params=params, optimizers=optimizers, state=state, mask=divide,
              revised_opacity=strategy.revised_opacity)
    audit["after_growth_before_pruning"] = len(params["means"])
    if audit["after_growth_before_pruning"] != audit["before"] + n_clone + n_split:
        raise RuntimeError("Native growth operation count does not match the allocation")
    events.append(audit)
    return n_clone, n_split
