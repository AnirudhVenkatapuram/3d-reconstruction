"""Source-pinned, build-only U2 driver; cannot launch setup or training.

An eventual campaign must freeze task/spec metadata separately. This candidate
only assembles an isolated trainer class and config; launch is hard-blocked.
"""
import copy,hashlib,json,types
from pathlib import Path
from eight_arm_worker import prepare_audited,bind_candidate,bind_map_candidate,bind_nz_candidate
from real_prefix_restore import make_real_prefix_verifier
from worker_skeleton import NotReleased

def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()

def validate_source_plan(plan_path,expected_plan_sha):
    path=Path(plan_path)
    if sha(path)!=expected_plan_sha:raise RuntimeError('historical source plan hash mismatch')
    plan=json.loads(path.read_text()); sources=plan.get('source_sha256')
    if not isinstance(sources,dict) or not sources:raise RuntimeError('empty source pins')
    root=path.parent/'source'
    for rel,digest in sources.items():
        p=(root/rel).resolve()
        if not p.is_relative_to(root.resolve()) or sha(p)!=digest:raise RuntimeError('frozen source mismatch: '+rel)
    return root

def load_runtime_dependencies(source_root):
    """Bind frozen FSGR code and installed exact native environment; no train."""
    import sys
    root=Path(source_root).resolve();sys.path.insert(0,str(root/'python'))
    import fsgr
    if not Path(fsgr.__file__).resolve().is_relative_to((root/'python').resolve()):
        raise RuntimeError('FSGR imported outside frozen source snapshot')
    import torch
    from nerfstudio.engine.trainer import Trainer
    from nerfstudio.engine.callbacks import TrainingCallbackLocation
    from nerfstudio.configs.method_configs import method_configs
    import nerfstudio.models.splatfacto as native_module
    import nerfstudio.engine.trainer as trainer_module
    import nerfstudio.scripts.train as train_module
    import nerfstudio.configs.base_config as base_module
    import gsplat.strategy.default as strategy_module
    from fsgr.config import FsgrModelConfig
    from fsgr.model import FsgrModel
    from fsgr.feature_steered_strategy import make_feature_steered_strategy
    from fsgr.research.paired_state import restore_sidecar,restore_rng,component_digests,state_digest
    from fsgr.research.controls import rebind_loaded_optimizer_parameters
    expected={native_module:'85aa04d985e970955a2d9fff1a70daf7bf2ef7273885a92a54b9ae2c96faa070',trainer_module:'dea32c3450b8e880a14a4c47f109abb8cd8a14e2e8e9875aca56abb68b0b2a99',strategy_module:'21e28f5c3782765a73388e5867078c0fc4f02f7f8eafd87c714f4535df8d8c63',train_module:'2a3b31c832427ca6c56b068a9b18039ea616834da5046852e0231c9df1b6d3c9',base_module:'403dd04541d0e8e1ffbfcf086590f2d3953ac3a9de1231aba6d95d59351efa9e'}
    for module,digest in expected.items():
        if sha(module.__file__)!=digest:raise RuntimeError('installed trainer/backend source hash differs')
    primitives=types.SimpleNamespace(load_sidecar=lambda p:torch.load(p,weights_only=False),rebind=rebind_loaded_optimizer_parameters,restore_sidecar=restore_sidecar,restore_rng=restore_rng,component_digests=component_digests,state_digest=state_digest,before_location=TrainingCallbackLocation.BEFORE_TRAIN_ITERATION,autocast=lambda trainer:torch.autocast(device_type='cuda',enabled=trainer.mixed_precision))
    return types.SimpleNamespace(Trainer=Trainer,after=TrainingCallbackLocation.AFTER_TRAIN_ITERATION,config=method_configs['splatfacto'],native_class=native_module.SplatfactoModel,wrapper_class=FsgrModel,wrapper_factory=FsgrModelConfig,strategy_factory=make_feature_steered_strategy,primitives=primitives)

def build_driver(task,deps):
    required={'capture','arm','prefixdir','prefix_metadata_sha256'}
    if not isinstance(task,dict) or set(task)!=required:raise ValueError('exact task identifiers and prefix pin required')
    capture=task['capture'];arm=task['arm']
    cfg=copy.deepcopy(deps.config)
    if getattr(cfg,'_target',None) is not deps.Trainer:raise RuntimeError('unexpected native TrainerConfig target')
    cfg.pipeline.model,policy,sources=prepare_audited(cfg.pipeline.model,deps.wrapper_factory,arm,capture)
    verifier=make_real_prefix_verifier(task['prefixdir'],deps.primitives,expected_meta_sha256=task['prefix_metadata_sha256'])
    # Subclass prevents modification of the shared Trainer class.
    class PausedTrainer(deps.Trainer):pass
    holder={}
    def verified(trainer):
        r=verifier(trainer);holder['trainer']=trainer;return r
    def resolve(camera):
        trainer=holder.get('trainer')
        if trainer is None:raise RuntimeError('camera access before restoration')
        names=trainer.pipeline.datamanager.train_dataset.image_filenames
        index=int(camera.metadata['cam_idx'])
        if not 0<=index<len(names):raise RuntimeError('camera index outside fitting data')
        return Path(names[index]).stem
    if arm in ('N','Z'):
        binding=bind_nz_candidate(PausedTrainer,arm,capture=capture,restore_and_verify=verified,native_class=deps.native_class,wrapper_class=deps.wrapper_class)
    elif arm in ('A','T','FA'):
        binding=bind_map_candidate(PausedTrainer,arm,capture=capture,restore_and_verify=verified,resolve_camera_stem=resolve,strategy_factory=deps.strategy_factory)
    else:
        binding=bind_candidate(PausedTrainer,arm,deps.after,verified,capture=capture)
    # Retain the exact pre-binding callable, but expose no path that invokes it.
    original_iteration=binding.get('original_train_iteration')
    if original_iteration is not deps.Trainer.train_iteration:
        raise RuntimeError('unexpected original Trainer iteration callable')
    class CorrectnessTrainer(PausedTrainer):
        def train(self, *args, **kwargs):
            raise NotReleased('correctness candidate cannot run a full fit')
    PausedTrainer._u2_original_train_iteration=original_iteration
    PausedTrainer._u2_correctness_class=CorrectnessTrainer
    cfg._target=PausedTrainer  # Normal path remains permanently paused.
    return cfg,PausedTrainer,dict(arm=arm,capture=capture,policy=policy,attention_dir=str(sources['attention_dir']),execution='HARD_BLOCKED')

def launch(*args,**kwargs):
    raise NotReleased('U2 driver cannot launch: scientific execution is not released')


def build_pinned_driver(task):
    """Perform real source preflight, then assemble a permanently paused driver."""
    required={'capture','arm','prefixdir','prefix_metadata_sha256','source_plan','source_plan_sha256'}
    if not isinstance(task,dict) or set(task)!=required:raise ValueError('source plan and task pins required')
    root=validate_source_plan(task['source_plan'],task['source_plan_sha256'])
    deps=load_runtime_dependencies(root)
    return build_driver({k:task[k] for k in ('capture','arm','prefixdir','prefix_metadata_sha256')},deps)
