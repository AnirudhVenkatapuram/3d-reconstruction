"""U2 paused integration skeleton; intentionally cannot execute a train step.

Adapted setup ordering from paired_shift_study.worker; no CLI or job submission.
Caller must supply a complete restore checker; correctness is NOT implied.
"""
from adapter import RoutedAdapter

class NotReleased(RuntimeError): pass

def bind_paused_worker(trainer_class, route, after_location, restore_and_verify):
    if route not in ('F','R','S') or not callable(restore_and_verify):
        raise ValueError('feature route and explicit restore verifier required')
    if getattr(trainer_class,'_u2_skeleton_bound',False):
        raise RuntimeError('trainer class already bound')
    setup_original=trainer_class.setup
    iteration_original=trainer_class.train_iteration
    def setup(self,*args,**kwargs):
        setup_original(self,*args,**kwargs)
        # Verifier must restore model/optimizers/schedulers/scaler/strategy,
        # cameras/RNG and confirm first RGB + photo loss; it must be implemented
        # by the eventual worker against pinned hashes, not this skeleton.
        receipt=restore_and_verify(self)
        required={'checkpoint_sha256','sidecar_sha256','component_digests_verified','first_rgb_verified','first_photo_loss_verified'}
        if not isinstance(receipt,dict) or not required.issubset(receipt):
            raise RuntimeError('complete verified restore receipt required')
        for name in ('checkpoint_sha256','sidecar_sha256'):
            value=receipt[name]
            if not isinstance(value,str) or len(value)!=64 or any(c not in '0123456789abcdef' for c in value):
                raise RuntimeError('missing valid source hash identity')
        for name in ('component_digests_verified','first_rgb_verified','first_photo_loss_verified'):
            if receipt[name] is not True: raise RuntimeError('restore verification did not pass')
        self._u2_restored_receipt=receipt
        self._u2_adapter=RoutedAdapter(self,route,after_location).install()
        # Deliberately no release token and no automatic progression.
    def blocked_iteration(self,step):
        raise NotReleased('U2 skeleton is paused; actual trainer/GPU correctness not established')
    blocked_iteration.__u2_guard__='hard-stop-v1'
    trainer_class.setup=setup; trainer_class.train_iteration=blocked_iteration
    trainer_class._u2_skeleton_bound=True
    return {'original_setup':setup_original,'original_train_iteration':iteration_original}
