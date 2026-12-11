"""Correct guard -> teacher -> route hook installation order."""
from contextlib import contextmanager
from integration import installed_controls
from resource_guard import guarded_callbacks


@contextmanager
def controlled_trainer(trainer, arm, sources, *, task_id, abort_sink, event_sink,
                       rng_state, restore_rng, state_digest, restored_receipt,
                       expected_model_class, after_location, atol, rtol):
    with guarded_callbacks(trainer, task_id=task_id, abort_sink=abort_sink, event_sink=event_sink):
        with installed_controls(trainer, arm, sources, rng_state=rng_state, restore_rng=restore_rng,
                state_digest=state_digest, restored_receipt=restored_receipt,
                expected_model_class=expected_model_class, after_location=after_location,
                atol=atol, rtol=rtol) as receipt:
            yield receipt
