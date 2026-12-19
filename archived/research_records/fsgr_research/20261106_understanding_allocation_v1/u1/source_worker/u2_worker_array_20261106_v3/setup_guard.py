"""Record pre-loop setup failures under a previously verified probe owner."""
from contextlib import contextmanager
from correctness_failure import failure_sink

@contextmanager
def record_probe_failure(task_dir,task_id,owner_sha,job_id):
    sink=failure_sink(task_dir,task_id,owner_sha,job_id)
    try:
        yield
    except BaseException as exc:
        # The bounded loop writes this marker itself. Never overwrite it.
        marker=__import__('pathlib').Path(task_dir)/'CORRECTNESS_FAILURE.json'
        if not marker.exists():
            try:sink(exc)
            except Exception as marker_error:exc.add_note('setup failure marker could not be written: '+str(marker_error))
        raise
