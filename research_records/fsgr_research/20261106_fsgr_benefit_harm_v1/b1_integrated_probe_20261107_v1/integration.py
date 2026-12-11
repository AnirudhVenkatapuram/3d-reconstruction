"""B1 candidate integration boundary; contains no launch or training entrypoint.

Inputs and restoration receipts remain the caller's responsibility. This module
does not itself verify the provenance or completeness of the provided receipt.
The caller must use a separately audited prefix restore and immutable source lock.
"""
from contextlib import contextmanager
from route_adapter import CandidateRouteAdapter
from teacher_data_guard import install_teacher_data_guard


@contextmanager
def installed_controls(trainer, arm, sources, *, rng_state, restore_rng, state_digest,
                       restored_receipt, expected_model_class, after_location,
                       atol=0.0, rtol=0.0):
    """Install the fitting guard then the route adapter on an existing trainer.

    This scope is a candidate for a bounded correctness worker, not a release
    decision. No training, job submission, or checkpoint loading is performed.
    Never continue using a trainer when installation or a step fails.
    """
    if arm not in {'C00', 'C10', 'C01', 'C11', 'CS'}:
        raise ValueError('only controlled feature arms are supported')
    if type(trainer.pipeline.model) is not expected_model_class:
        raise RuntimeError('model class does not match the pinned expected class')
    required = ('component_digests_verified', 'first_rgb_verified', 'first_photo_loss_verified')
    if not isinstance(restored_receipt, dict) or not all(restored_receipt.get(k) is True for k in required):
        raise RuntimeError('verified restored state and native first forward required')
    model = trainer.pipeline.model
    names = ('_maybe_load_vggt', '_render_perceptual_tokens', 'get_loss_dict')
    # Preserve instance-vs-class method layout exactly when removing monkeypatches.
    original = {name: (name in vars(model), vars(model).get(name)) for name in names}
    adapter = None
    try:
        teacher_receipt = install_teacher_data_guard(
            trainer, arm, sources, rng_state=rng_state, restore_rng=restore_rng,
            state_digest=state_digest)
        adapter = CandidateRouteAdapter(trainer, arm, after_location, atol=atol, rtol=rtol).install()
        yield {'teacher': teacher_receipt, 'adapter': adapter,
               'status': 'CANDIDATE_ONLY_NOT_GPU_VERIFIED'}
        if adapter.pending is not None:
            raise RuntimeError('unconsumed route capture; discard this trainer')
    finally:
        if adapter is not None and adapter.installed:
            # If capture is pending, preserve the hard failure; restoring callbacks
            # avoids leaving monkeypatches on a trainer that must be discarded.
            if adapter.pending is not None:
                adapter.pending = None
            adapter.uninstall()
        for name, (had_own, value) in original.items():
            if had_own:
                setattr(model, name, value)
            elif name in vars(model):
                delattr(model, name)


def train_or_submit(*args, **kwargs):
    raise RuntimeError('not released: this module never trains or submits jobs')
