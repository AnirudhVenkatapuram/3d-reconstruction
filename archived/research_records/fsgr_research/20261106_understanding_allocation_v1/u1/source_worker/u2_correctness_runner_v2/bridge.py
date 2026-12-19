"""Unreleased source-pinned correctness wiring; never runs a training operation."""
from contextlib import ExitStack
from pathlib import Path
import hashlib
import json

SNAPSHOT = Path(__file__).resolve().parent.parent / 'u2_integrated_guard_v2'
MANIFEST_SHA256 = 'd33e246a781c4c8f9076c2af6b950a4c1e2a2cdafa263196914fab5c371efb29'

class Unavailable(RuntimeError): pass

def verify_snapshot():
    manifest = SNAPSHOT / 'SOURCE_PIN.json'
    raw = manifest.read_bytes()
    if hashlib.sha256(raw).hexdigest() != MANIFEST_SHA256:
        raise Unavailable('integrated candidate manifest changed')
    pins = json.loads(raw)
    if set(pins) != {p.name for p in SNAPSHOT.glob('*.py')}:
        raise Unavailable('candidate source set changed')
    for name, expected in pins.items():
        path = (SNAPSHOT / name).resolve()
        if path.parent != SNAPSHOT.resolve() or hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise Unavailable('candidate source changed: ' + name)
    return pins

def check_restore(receipt):
    needed = ('component_digests_verified','first_rgb_verified','first_photo_loss_verified')
    if not isinstance(receipt, dict) or any(receipt.get(k) is not True for k in needed):
        raise Unavailable('missing restored component/RGB/loss evidence')
    if receipt.get('first_photo_loss_basis') != 'same-source whole native loss dictionary digest':
        raise Unavailable('historical photo loss basis not established')
    return 'restore-evidence-present'

def check_gradient(observation):
    # This validates a proposed observation contract, not GPU gradients themselves.
    fields = {'teacher_frozen', 'feature_nonzero', 's_applied_zero', 'f_r_total_loss_equal',
              'f_r_continuous_gradients_equal', 'extra_backward_equal', 'adc_absgrad_reference_equal',
              'scaler_state_equal'}
    if not isinstance(observation, dict) or set(observation) != fields or any(observation[k] is not True for k in fields):
        raise Unavailable('incomplete or failed gradient correctness observation')
    return 'gradient-evidence-present'

def check_map(observation):
    fields = {'train_camera_identity', 'transform_order', 'half_shift', 'histogram_equal',
              'map_nonconstant', 'selection_changed', 'guided_shadow_equal'}
    if not isinstance(observation, dict) or set(observation) != fields or any(observation[k] is not True for k in fields):
        raise Unavailable('incomplete or failed map correctness observation')
    return 'map-evidence-present'

def _mockable_scope_inspection(driver, iteration, candidate, trainer, *, task_dir, owner_sha256,
                               slurm_id, callback_type, before_location):
    """Exercise only scope acquisition and restore evidence; performs zero iteration calls.

    This internal seam accepts mocks for CPU testing. It is not an authorized probe executor.
    """
    driver.verify_snapshot(candidate.snapshot_dir, candidate.snapshot_sha)
    check_restore(getattr(trainer, '_u2_restored_receipt', None))
    with ExitStack() as stack:
        handle = stack.enter_context(iteration.automatic_guarded_recording(
            candidate, trainer, task_dir=task_dir, owner_sha256=owner_sha256, slurm_id=slurm_id,
            callback_type=callback_type, before_location=before_location))
        if not isinstance(handle, dict) or not callable(handle.get('pre_step_check')) or not isinstance(handle.get('precheck'), dict):
            raise Unavailable('guard scope failed to bind initial and callback checks')
        handle['pre_step_check']()
        return 'scope-inspected-no-training'

def prepare_candidate(*args, **kwargs):
    # Deliberately no dynamic imports, Trainer setup or call to the internal seam.
    # A future version must bind trusted release and concrete probe implementation first.
    raise Unavailable('U2 correctness execution and candidate setup are unconditionally blocked')
