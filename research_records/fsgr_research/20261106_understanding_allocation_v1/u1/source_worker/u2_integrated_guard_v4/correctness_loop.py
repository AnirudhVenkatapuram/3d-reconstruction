"""Blocked one-step correctness candidate; no scientific fit or job submission."""
from dataclasses import dataclass
from correctness_release import authorize_correctness
from integrated_driver import _require_setup, verify_snapshot
from iteration_guard import automatic_guarded_recording
from diagnostics import compare_gradient_probe, compare_map_probe
from worker_skeleton import NotReleased

@dataclass(frozen=True)
class OneStep:
    step: int
    def __post_init__(self):
        if type(self.step) is not int or self.step != 1001:
            raise ValueError('candidate permits only the first restored prefix step')

def run_correctness(candidate, trainer, bounds, *, release, task_dir, owner_sha256, slurm_id,
                    callback_type, before_location, after_location, observations):
    """One state-updating iteration followed by provisional observation checks.

    Release gate currently unconditionally refuses. Observations are caller-supplied,
    therefore passing diagnostics does not establish their provenance or GPU validity.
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
    if not isinstance(observations,dict) or set(observations) - {'gradient','map'} or not observations:
        raise NotReleased('explicit diagnostic observations required')
    if getattr(trainer,'_u2_correctness_step_used',False): raise NotReleased('one-step allowance exhausted')
    trainer._u2_correctness_step_used=True
    # The original updates state: this is NOT a no-update gradient probe.
    with automatic_guarded_recording(candidate,trainer,task_dir=task_dir,owner_sha256=owner_sha256,
                                    slurm_id=slurm_id,callback_type=callback_type,before_location=before_location):
        for callback in trainer.callbacks: callback.run_callback_at_location(bounds.step,location=before_location)
        result=original(trainer,bounds.step)
        for callback in trainer.callbacks: callback.run_callback_at_location(bounds.step,location=after_location)
        checks={}
        if 'gradient' in observations:checks['gradient']=compare_gradient_probe(**observations['gradient'])
        if 'map' in observations:checks['map']=compare_map_probe(**observations['map'])
    verify_snapshot(candidate.snapshot_dir,candidate.snapshot_sha)
    return result,checks
