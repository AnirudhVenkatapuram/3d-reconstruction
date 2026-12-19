"""B2 candidate wiring. Entry remains blocked; not validated on CUDA or data."""
from contextlib import ExitStack
from pathlib import Path
import os
import traceback
import time
import durable
import fit_core
import release_gate
import resource_guard
import control_scope
import native_fitting_guard
import runtime_binding


def execute(spec, bundle, *, native_iteration, checkpoint, output, native_scope, feature_scope):
    """Dependency-injected core; production caller constructs the real scopes."""
    trainer, state = bundle['trainer'], bundle['state']
    restored = bundle['prefix_verifier'](trainer)
    for key in ('checkpoint_sha256', 'sidecar_sha256'):
        if restored.get(key) != spec[key]: raise RuntimeError('restored prefix identity differs: ' + key)
    for key in ('component_digests_verified', 'first_rgb_verified', 'first_photo_loss_verified'):
        if restored.get(key) is not True: raise RuntimeError('restored prefix verification missing: ' + key)
    with durable.resource_sinks(output) as (abort_sink, event_sink):
        scope = fit_core.scope_for(spec['arm'],
            lambda arm: native_scope(arm, abort_sink, event_sink),
            lambda arm: feature_scope(arm, abort_sink, event_sink, restored))
        with scope:
            def boundary(step):
                if step == 1001 or step == 29999 or step % 100 == 0:
                    event_sink({'event': 'completed_training_step', 'step': step, 'monotonic': time.monotonic()})
            fit_core.run_schedule(trainer, native_iteration, bundle['before'], bundle['after'], boundary)
        return checkpoint(trainer, state, spec, output)


def run(spec, provider, output):
    from nerfstudio.engine.trainer import Trainer
    trainer_class = Trainer
    bundle = provider.build(spec)
    trainer, state = bundle['trainer'], bundle['state']
    if type(trainer) is not bundle['expected_trainer_class'] or not isinstance(trainer, trainer_class):
        raise RuntimeError('unexpected trainer class')
    if trainer.mixed_precision or trainer.use_grad_scaler: raise RuntimeError('scaler recipe differs')
    def native_scope(arm, abort, event):
        stack = ExitStack()
        try:
            stack.enter_context(resource_guard.guarded_callbacks(trainer, task_id=spec['task_id'], abort_sink=abort, event_sink=event))
            catalog = runtime_binding.load_catalog(spec['binding_catalog_path'], spec['binding_catalog_sha256'], spec['capture'])
            stack.enter_context(native_fitting_guard.fitting_only(trainer, arm, catalog))
            return stack
        except BaseException:
            stack.close()
            raise
    def feature_scope(arm, abort, event, restored):
        return control_scope.controlled_trainer(trainer, arm, bundle['sources'], task_id=spec['task_id'],
            abort_sink=abort, event_sink=event, rng_state=state.rng_state, restore_rng=state.restore_rng,
            state_digest=state.state_digest, restored_receipt=restored,
            expected_model_class=bundle['expected_model_class'], after_location=bundle['after'],
            atol=spec['atol'], rtol=spec['rtol'], input_catalog=bundle['input_catalog'],
            expected_cache_class=bundle['expected_cache_class'], expected_teacher_class=bundle['expected_teacher_class'], teacher_spec=spec)
    import checkpoint_policy
    return execute(spec, bundle, native_iteration=Trainer.train_iteration, checkpoint=checkpoint_policy.save,
                   output=output, native_scope=native_scope, feature_scope=feature_scope)


def recorded_run(spec, provider, output):
    root = Path(output)
    if root.resolve() != Path(spec['output_dir']).resolve(): raise RuntimeError('output differs from lock')
    root.mkdir(parents=False, exist_ok=False)
    record = {'status':'FAIL', 'task_id':spec['task_id'], 'phase':'B2', 'arm':spec['arm'],
              'slurm_id':os.environ.get('SLURM_JOB_ID'), 'accounting_state':'RUNNING',
              'source_and_input_sha256':spec['source_and_input_sha256']}
    try:
        record['checkpoint'] = run(spec, provider, root)
        record['status'] = 'FIT_FINISHED_SCORER_NOT_IMPLEMENTED'
        return record
    except BaseException as exc:
        record.update(error=repr(exc), traceback=traceback.format_exc())
        raise
    finally:
        durable.write_once(root / 'receipt.json', record)
