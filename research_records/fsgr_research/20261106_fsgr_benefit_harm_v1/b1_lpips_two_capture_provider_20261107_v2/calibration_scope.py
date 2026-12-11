"""Blocked train-only LPIPS scope using exact probe fitting/teacher controls."""
from contextlib import contextmanager
from resource_guard import guarded_callbacks
from runtime_binding import _bound_training_inputs
import calibration_candidate as calibration

@contextmanager
def _training_scope(trainer, catalog, spec, *, abort_sink, event_sink, expected_cache_class, expected_teacher_class):
    # Deliberately no route adapter: calibration must see the unmodified
    # beta-weighted VGGT objective, before route manipulation.
    with guarded_callbacks(trainer,task_id=spec['task_id'],abort_sink=abort_sink,event_sink=event_sink):
        with _bound_training_inputs(trainer,catalog,expected_cache_class=expected_cache_class,
                expected_teacher_class=expected_teacher_class,teacher_spec=spec) as receipt:
            yield receipt

def _measure_view(trainer,camera,batch,train_filenames,locked_scene,view_path,render,lpips,state_digest):
    calibration.verify_view_identity(camera,batch,train_filenames,locked_scene,view_path)
    teacher=trainer.pipeline.model._maybe_load_vggt() # guarded + attested before use
    if teacher is None: raise RuntimeError('attested teacher missing')
    outputs=render()
    return calibration.measure_rgb_gradients(model=trainer.pipeline.model,outputs=outputs,batch=batch,lpips_alex=lpips,state_digest=state_digest)

def collect(*args,**kwargs):
    raise RuntimeError('NOT RELEASED: no approved calibration execution entry')
