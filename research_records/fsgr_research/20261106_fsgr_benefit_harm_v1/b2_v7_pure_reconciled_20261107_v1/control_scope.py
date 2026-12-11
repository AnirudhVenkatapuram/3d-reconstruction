"""Correct guard -> teacher -> route hook installation order."""
from contextlib import contextmanager
from integration import installed_controls
from resource_guard import guarded_callbacks
from runtime_binding import _bound_training_inputs


@contextmanager
def controlled_trainer(trainer, arm, sources, *, task_id, abort_sink, event_sink,
                       rng_state, restore_rng, state_digest, restored_receipt,
                       expected_model_class, after_location, atol, rtol, input_catalog,
                       expected_cache_class, expected_teacher_class, teacher_spec):
    with guarded_callbacks(trainer, task_id=task_id, abort_sink=abort_sink, event_sink=event_sink):
        with _bound_training_inputs(trainer, input_catalog, expected_cache_class=expected_cache_class,
                                   expected_teacher_class=expected_teacher_class, teacher_spec=teacher_spec) as binding:
            with installed_controls(trainer, arm, sources, rng_state=rng_state, restore_rng=restore_rng,
                    state_digest=state_digest, restored_receipt=restored_receipt,
                    expected_model_class=expected_model_class, after_location=after_location,
                    atol=atol, rtol=rtol) as receipt:
                yield {'teacher_route': receipt, 'input_binding': binding}
