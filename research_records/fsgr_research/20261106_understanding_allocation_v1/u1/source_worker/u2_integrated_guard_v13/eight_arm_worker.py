"""U2 eight-arm candidate factory. Every train iteration is hard-blocked.

Source structure adapted from paired_shift_study.worker; no executable CLI,
no Slurm or output handling, and no released correctness/science mode.
"""
import copy
import hashlib
from pathlib import Path
from worker_skeleton import bind_paused_worker, NotReleased
from audited_sources import load_audited_sources, bind_inputs_to_model

ARMS={
 'N': dict(native=True, feature=False, route=None, map=None),
 'Z': dict(native=False, feature=False, route=None, map=None),
 'S': dict(native=False, feature=True, route='S', map=None),
 'F': dict(native=False, feature=True, route='F', map=None),
 'R': dict(native=False, feature=True, route='R', map=None),
 'A': dict(native=False, feature=False, route=None, map='aligned'),
 'T': dict(native=False, feature=False, route=None, map='shifted'),
 'FA':dict(native=False, feature=True, route=None, map='aligned'),
}

class IncompleteWorker(RuntimeError): pass

def source_identity(path, expected_sha256):
    if not isinstance(expected_sha256,str) or len(expected_sha256)!=64 or any(c not in '0123456789abcdef' for c in expected_sha256): raise ValueError('invalid expected source hash')
    digest=hashlib.sha256(Path(path).read_bytes()).hexdigest()
    if digest!=expected_sha256: raise RuntimeError('paired source snapshot hash mismatch')
    return digest

def model_config_for_arm(native_config, fsgr_factory, arm):
    """Adapt paired runner's native/wrapper model config separation.

    Returned map policy is an instruction to a future worker, NOT installed.
    """
    if arm not in ARMS: raise ValueError('unknown U2 arm')
    policy=ARMS[arm]
    if policy['native']: return copy.deepcopy(native_config),copy.deepcopy(policy)
    model=fsgr_factory()
    for key,value in vars(native_config).items():
        if key!='_target': setattr(model,key,copy.deepcopy(value))
    model.guidance_mode='activation'
    model.enable_perceptual_loss=policy['feature']
    model.beta=1e-5 if policy['feature'] else 0.
    model.saliency_weighted_l1=False
    model.densify_saliency_lambda=0.  # map strategy installs only after restore
    model.feature_cache_dir=None  # unresolved: actual feature cache must be pinned
    model.output_depth_during_training=False
    return model,copy.deepcopy(policy)

def bind_candidate(trainer_class, arm, after_location, restore_and_verify, *, capture):
    """Bind F/R/S restore + adapter, or strictly abort setup for other arms."""
    if arm not in ARMS: raise ValueError('unknown U2 arm')
    policy=ARMS[arm]
    sources=load_audited_sources(capture)
    if policy['feature'] and not sources['teacher_token_cache_verified']:
        raise IncompleteWorker('feature token-compatible cache provenance not verified')
    if policy['route']:
        return bind_paused_worker(trainer_class,policy['route'],after_location,restore_and_verify)
    if getattr(trainer_class,'_u2_skeleton_bound',False): raise RuntimeError('trainer class already bound')
    original_setup=trainer_class.setup; original_iteration=trainer_class.train_iteration
    def blocked_setup(self,*args,**kwargs):
        raise IncompleteWorker('native/map/interaction setup not wired or correctness-verified')
    def blocked_iteration(self,step): raise NotReleased('U2 eight-arm candidate is paused')
    trainer_class.setup=blocked_setup; trainer_class.train_iteration=blocked_iteration
    trainer_class._u2_skeleton_bound=True
    return dict(original_setup=original_setup,original_train_iteration=original_iteration)


def prepare_audited(native_config, fsgr_factory, arm, capture):
    """Read hash-locked discovery metadata, apply configuration, fail closed."""
    sources=load_audited_sources(capture)
    config,policy=model_config_for_arm(native_config,fsgr_factory,arm)
    if not policy['native']:
        bind_inputs_to_model(config,arm,sources)
    return config,policy,sources


def bind_map_candidate(trainer_class, arm, *, capture, restore_and_verify, resolve_camera_stem, strategy_factory):
    """After setup/restore, attach real-map wrapper; training remains blocked."""
    from map_strategy_adapter import install_map_control
    if arm not in ('A','T','FA') or not all(callable(f) for f in (restore_and_verify,resolve_camera_stem,strategy_factory)):
        raise ValueError('map arm, restore verifier, camera resolver and strategy factory required')
    if getattr(trainer_class,'_u2_skeleton_bound',False): raise RuntimeError('trainer class already bound')
    sources=load_audited_sources(capture)
    original_setup=trainer_class.setup;original_iteration=trainer_class.train_iteration
    def setup(self,*args,**kwargs):
        original_setup(self,*args,**kwargs)
        receipt=restore_and_verify(self)
        if not isinstance(receipt,dict):raise RuntimeError('restore receipt missing')
        for name in ('checkpoint_sha256','sidecar_sha256'):
            value=receipt.get(name)
            if not isinstance(value,str) or len(value)!=64 or any(c not in '0123456789abcdef' for c in value):raise RuntimeError('invalid restored input hash')
        for name in ('component_digests_verified','first_rgb_verified','first_photo_loss_verified'):
            if receipt.get(name) is not True:raise RuntimeError('restore parity not verified')
        self._u2_restored_receipt=receipt
        self._u2_map_receipt=install_map_control(self,arm,sources,resolve_camera_stem,strategy_factory)
    def blocked_iteration(self,step):raise NotReleased('U2 eight-arm candidate is paused')
    blocked_iteration.__u2_guard__='hard-stop-v1'
    trainer_class.setup=setup;trainer_class.train_iteration=blocked_iteration;trainer_class._u2_skeleton_bound=True
    return dict(original_setup=original_setup,original_train_iteration=original_iteration)


def bind_nz_candidate(trainer_class, arm, *, capture, restore_and_verify, native_class, wrapper_class):
    """Verify actual N/Z model type + real-prefix restore, permanently pause."""
    if arm not in ('N','Z') or not callable(restore_and_verify):raise ValueError('N/Z and restore verifier required')
    if getattr(trainer_class,'_u2_skeleton_bound',False):raise RuntimeError('trainer class already bound')
    load_audited_sources(capture)
    original_setup=trainer_class.setup; original_iteration=trainer_class.train_iteration
    def setup(self,*args,**kwargs):
        original_setup(self,*args,**kwargs)
        model=self.pipeline.model; expected=native_class if arm=='N' else wrapper_class
        if type(model) is not expected:raise RuntimeError('N/Z model type is not prescribed class')
        if arm=='Z' and (model.config.enable_perceptual_loss or model.config.beta!=0 or model.config.saliency_weighted_l1):
            raise RuntimeError('Z guidance is not disabled')
        receipt=restore_and_verify(self)
        for key in ('component_digests_verified','first_rgb_verified','first_photo_loss_verified'):
            if not isinstance(receipt,dict) or receipt.get(key) is not True:raise RuntimeError('missing prefix parity')
        if receipt.get('first_photo_loss_basis')!='same-source whole native loss dictionary digest':
            raise RuntimeError('native loss parity basis missing')
        self._u2_restored_receipt=receipt
    def blocked_iteration(self,step):raise NotReleased('U2 N/Z candidate is paused')
    blocked_iteration.__u2_guard__='hard-stop-v1'
    trainer_class.setup=setup;trainer_class.train_iteration=blocked_iteration;trainer_class._u2_skeleton_bound=True
    return dict(original_setup=original_setup,original_train_iteration=original_iteration)
