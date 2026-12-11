"""Released-by-no-one bounded candidate, never an unrestricted fit."""
from contextlib import nullcontext
import time
import torch
from correctness_release import authorize_correctness
from correctness_failure import failure_sink
from integrated_driver import _require_setup,verify_snapshot
from iteration_guard import automatic_guarded_recording
from refinement_schedule import FrozenSchedule,witness_growth,ScheduleRefused
from parent_observer import observe_parents,canonical_masks
from lineage_witness import lineage_scope
from event_compare import capture_internal
from diagnostic_collector import load_state_primitives, capture_boundary, capture_adc_consumption
from source_coverage import PAIRED_STATE_SHA
from scoped_feature_probe import scoped_feature_probe
from worker_skeleton import NotReleased

def photo_adc_digest(adapter,model,primitive):
    if adapter is None or adapter.pending is None:raise RuntimeError('missing photometric ADC capture')
    captured=adapter.pending[3]
    if captured.projected is not model.info.get('means2d') or not captured.use_absgrad:raise RuntimeError('invalid photometric ADC capture identity')
    return primitive.state_digest(captured.photo_scaled)

def run(candidate,trainer,bounds,*,release,task_dir,owner_sha256,slurm_id,callback_type,before_location,after_location,require_feature_gradient,deadline=None):
    authorize_correctness(release=release,candidate=candidate,bounds=bounds)
    if type(bounds) is not FrozenSchedule:raise NotReleased('exact frozen schedule required')
    verify_snapshot(candidate.snapshot_dir,candidate.snapshot_sha);_require_setup(candidate,trainer)
    paused=candidate.trainer_class
    if type(trainer) is not paused.__dict__.get('_u2_correctness_class'):raise NotReleased('designated correctness trainer required')
    original=paused.__dict__.get('_u2_original_train_iteration')
    if original is not paused.__bases__[0].train_iteration:raise NotReleased('trainer method identity changed')
    primitive=load_state_primitives(PAIRED_STATE_SHA)
    if type(require_feature_gradient) is not bool:raise NotReleased('explicit feature probe choice required')
    arm=candidate.row['arm']
    if require_feature_gradient and arm not in ('F','R','S','FA'):raise NotReleased('invalid feature arm')
    if getattr(trainer,'_u2_correctness_step_used',False):raise NotReleased('schedule already consumed')
    failure=failure_sink(task_dir,candidate.row['task_id'],owner_sha256,slurm_id)
    trainer._u2_correctness_step_used=True
    try:
        strategy=trainer.pipeline.model.strategy
        with automatic_guarded_recording(candidate,trainer,task_dir=task_dir,owner_sha256=owner_sha256,slurm_id=slurm_id,callback_type=callback_type,before_location=before_location) as guarded:
            with lineage_scope(trainer,candidate.snapshot_sha) as lineage:
              pre_event=[]; first_diagnostic=None
              def record_pre_event():pre_event.append(lineage.pre_event(primitive))
              with witness_growth(strategy,bounds.event_step,before_growth=record_pre_event) as seen:
                for step in range(bounds.start_step,bounds.end_step+1):
                    if deadline is not None and time.monotonic() >= deadline:raise TimeoutError('correctness time cap exhausted')
                    # Match Nerfstudio Trainer.train ordering before callbacks.
                    trainer.step=step
                    trainer.pipeline.train()
                    lineage.boundary()
                    for callback in trainer.callbacks:callback.run_callback_at_location(step,location=before_location)
                    lineage.boundary()
                    adapter=getattr(trainer,'_u2_fa_route_adapter' if arm=='FA' else '_u2_adapter',None)
                    scope=scoped_feature_probe(adapter,arm,trainer,primitive) if require_feature_gradient and step==bounds.start_step else nullcontext(None)
                    if step==bounds.start_step:
                        before=capture_boundary(trainer,primitive,'before_iteration')
                    with scope as feature_probe:
                        iteration_result=original(trainer,step)
                    if step==bounds.start_step:
                        after=capture_boundary(trainer,primitive,'after_iteration',losses=iteration_result)
                        feature=None if feature_probe is None else feature_probe.result
                        photo_adc_sha=None
                        if arm in ('F','R','S','FA'):
                            photo_adc_sha=photo_adc_digest(adapter,trainer.pipeline.model,primitive)
                    lineage.boundary()
                    if step==bounds.start_step:
                        with capture_adc_consumption(trainer,step) as adc:
                            for callback in trainer.callbacks:callback.run_callback_at_location(step,location=after_location)
                        post=capture_boundary(trainer,primitive,'after_callbacks')
                        first_diagnostic={'before':before,'after_iteration':after,'after_callbacks':post,
                                          'adc_absgrad_sha256':primitive.state_digest(adc['absgrad']),
                                          'photo_adc_sha256':photo_adc_sha,
                                          'feature':None if feature is None else {'route':feature['gradient']['route'],
                                              'raw_sha256':primitive.state_digest(feature['gradient']['raw']),
                                              'applied_sha256':primitive.state_digest(feature['gradient']['applied']),
                                              'raw_nonzero':bool(torch.any(feature['gradient']['raw'] != 0)),
                                              'applied_nonzero':bool(torch.any(feature['gradient']['applied'] != 0))}}
                    elif step==bounds.event_step:
                        with observe_parents(trainer.pipeline.model,step) as observation:
                            with lineage.observation_scope(observation):
                                for callback in trainer.callbacks:callback.run_callback_at_location(step,location=after_location)
                    else:
                        for callback in trainer.callbacks:callback.run_callback_at_location(step,location=after_location)
                if not seen:raise ScheduleRefused('prescribed growth callback not observed')
                masks=canonical_masks(observation,seen[0])
                lineage.boundary()
                if len(pre_event)!=1:raise ScheduleRefused('missing or duplicate pre-event state')
                event=capture_internal(lineage,candidate.row,pre_event[0],masks) if arm in ('A','T') else None
            if guarded['donor']:
                if guarded['tape'] is None:raise RuntimeError('donor tape missing')
                guarded['tape'].finish()
            elif guarded['tape'] is not None:
                raise RuntimeError('unexpected non-donor tape')
        verify_snapshot(candidate.snapshot_dir,candidate.snapshot_sha)
        return {'first_step_diagnostic':first_diagnostic,'conditional_event':event,'first_step':bounds.start_step,'last_step':bounds.end_step,'growth_callback_observed':bool(seen),'parent_masks':masks,'lineage_comparison':'UNVERIFIED','pre_event':pre_event[0]}
    except BaseException as exc:
        trainer._u2_probe_discarded=True
        try:failure(exc)
        except Exception as err:exc.add_note('failure marker could not be written: '+str(err))
        raise
