"""Blocked one-step correctness candidate; no scientific fit or job submission."""
from dataclasses import dataclass
from contextlib import nullcontext
from scoped_feature_probe import scoped_feature_probe
from correctness_failure import failure_sink
from correctness_release import authorize_correctness
from integrated_driver import _require_setup, verify_snapshot
from iteration_guard import automatic_guarded_recording
from diagnostic_collector import load_state_primitives, capture_boundary, capture_adc_consumption
from worker_skeleton import NotReleased

@dataclass(frozen=True)
class OneStep:
    step: int
    def __post_init__(self):
        if type(self.step) is not int or self.step != 1001:
            raise ValueError('candidate permits only the first restored prefix step')

def run_correctness(candidate, trainer, bounds, *, release, task_dir, owner_sha256, slurm_id,
                    callback_type, before_location, after_location, state_source_sha256, require_feature_gradient):
    """Capture direct boundary observations around one state-updating iteration.

    The release gate unconditionally refuses; no correctness decision is emitted.
    """
    authorize_correctness(release=release, candidate=candidate, bounds=bounds)
    if type(bounds) is not OneStep: raise NotReleased('frozen one-step bound required')
    verify_snapshot(candidate.snapshot_dir,candidate.snapshot_sha)
    _require_setup(candidate,trainer)
    paused=candidate.trainer_class
    if type(trainer) is not paused.__dict__.get('_u2_correctness_class'):
        raise NotReleased('designated correctness trainer required')
    original=paused.__dict__.get('_u2_original_train_iteration')
    if original is not paused.__bases__[0].train_iteration:
        raise NotReleased('retained original iteration identity changed')
    if type(require_feature_gradient) is not bool: raise NotReleased('explicit feature probe selection required')
    arm=candidate.row['arm']
    if require_feature_gradient and arm not in ('F','R','S','FA'): raise NotReleased('feature probe requires a feature arm')
    primitive=load_state_primitives(state_source_sha256)
    if getattr(trainer,'_u2_correctness_step_used',False): raise NotReleased('one-step allowance exhausted')
    trainer._u2_correctness_step_used=True
    failure=failure_sink(task_dir,candidate.row['task_id'],owner_sha256,slurm_id)
    # The original updates state: this is NOT a no-update gradient probe.
    try:
        with automatic_guarded_recording(candidate,trainer,task_dir=task_dir,owner_sha256=owner_sha256,
                                        slurm_id=slurm_id,callback_type=callback_type,before_location=before_location):
            trainer.step=bounds.step
            trainer.pipeline.train()
            for callback in trainer.callbacks: callback.run_callback_at_location(bounds.step,location=before_location)
            before=capture_boundary(trainer,primitive,'before_iteration')
            adapter=(getattr(trainer,'_u2_fa_route_adapter',None) if arm=='FA' else getattr(trainer,'_u2_adapter',None))
            scope=scoped_feature_probe(adapter,arm,trainer,primitive) if require_feature_gradient else nullcontext(None)
            with scope as probe:
                result=original(trainer,bounds.step)
            feature=None if probe is None else probe.result
            after=capture_boundary(trainer,primitive,'after_iteration',losses=result)
            with capture_adc_consumption(trainer,bounds.step) as consumed:
                for callback in trainer.callbacks: callback.run_callback_at_location(bounds.step,location=after_location)
            callbacks=capture_boundary(trainer,primitive,'after_callbacks')
        verify_snapshot(candidate.snapshot_dir,candidate.snapshot_sha)
    except BaseException as exc:
        trainer._u2_probe_discarded=True
        try:failure(exc)
        except Exception as marker_error:exc.add_note('failure marker could not be written: '+str(marker_error))
        raise
    return {'before':before,'after_iteration':after,'after_callbacks':callbacks,'adc_consumed':consumed,'feature_gradient':feature if require_feature_gradient else 'UNAVAILABLE'}
