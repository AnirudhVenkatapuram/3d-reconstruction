"""Unreleased B2 native N / disabled-wrapper Z setup candidate."""
import inspect
import json
from pathlib import Path
import release_gate

PROVIDER_IMPLEMENTATION_READY = False


def validate_recipe(config, spec, native_class, wrapper_class):
    if spec['arm'] not in ('N', 'Z') or spec['context'] != 'off':
        raise RuntimeError('only map-off N/Z is supported')
    if config.machine.seed != spec['seed'] or config.max_num_iterations != 28999:
        raise RuntimeError('incorrect seed or training range')
    if config.mixed_precision is not False or config.use_grad_scaler is not False:
        raise RuntimeError('native precision recipe differs')
    model = config.pipeline.model
    if model._target is not (native_class if spec['arm'] == 'N' else wrapper_class):
        raise RuntimeError('native/wrapper target class mismatch')
    if not model.use_absgrad: raise RuntimeError('native absgrad required')
    if spec['arm'] == 'Z':
        expected = {'enable_perceptual_loss': False, 'beta': 0., 'saliency_weighted_l1': False,
                    'densify_saliency_lambda': 0., 'max_gaussians': 0, 'feature_cache_dir': None}
        if any(getattr(model, name, None) != value for name, value in expected.items()):
            raise RuntimeError('wrapper must disable feature and map guidance')


def build_config(config, output):
    """Copy a constructed native config and assign the diagnostic target; no trainer setup."""
    import copy
    from nerfstudio.engine.trainer import Trainer
    if config._target is not Trainer:raise RuntimeError('native trainer target differs')
    result=copy.deepcopy(config)
    if result._target is not Trainer:raise RuntimeError('copied trainer target differs')
    class NZDiagnosticTrainer(Trainer):
        def train(self, *args, **kwargs):raise RuntimeError('diagnostic trainer cannot train')
        def train_iteration(self, *args, **kwargs):raise RuntimeError('ordinary training is blocked')
    result._target=NZDiagnosticTrainer
    result.output_dir=Path(output)
    return result

def build(spec):
    if not PROVIDER_IMPLEMENTATION_READY:
        raise RuntimeError('NOT RELEASED: N/Z provider is not reviewed')
    checked, _ = release_gate.check(spec['master_receipt_path'], spec['spec_path'])
    if checked != spec: raise RuntimeError('caller spec differs from approved spec')
    output_root = Path(spec['setup_output_root']).resolve(strict=True)
    output = Path(spec['setup_output_dir']).resolve()
    if not output.is_relative_to(output_root) or output == output_root or output.exists():
        raise RuntimeError('setup output must be a fresh child of approved root')
    from legacy_bridge import construct_in_subprocess, legacy_module, runtime_dependencies
    config, constructed = construct_in_subprocess(spec)
    row = constructed['row']; deps = runtime_dependencies(spec)
    validate_recipe(config, spec, deps.native_class, deps.wrapper_class)
    prefix = Path(row['prefixdir']); metadata_path = prefix/'paired_prefix.json'
    if release_gate.sha256(metadata_path) != row['prefix_metadata_sha256']:
        raise RuntimeError('prefix metadata changed')
    metadata = json.loads(metadata_path.read_text())
    if metadata.get('step') != 1000 or metadata.get('next_step') != 1001:
        raise RuntimeError('wrong prefix step')
    if metadata.get('checkpoint_sha256') != spec['checkpoint_sha256'] or metadata.get('sidecar_sha256') != spec['sidecar_sha256']:
        raise RuntimeError('checkpoint/sidecar differs from spec')
    if release_gate.sha256(metadata['checkpoint']) != spec['checkpoint_sha256'] or release_gate.sha256(prefix/'sidecar.pt') != spec['sidecar_sha256']:
        raise RuntimeError('checkpoint/sidecar bytes changed')
    from nerfstudio.engine.trainer import Trainer
    if config._target is not Trainer or deps.Trainer is not Trainer: raise RuntimeError('trainer identity differs')
    config = build_config(config, output)
    NZDiagnosticTrainer = config._target
    from config_lock import verify_live_config
    import layout
    layout.validate_config(config, spec)
    verify_live_config(config, spec)
    trainer = config.setup(local_rank=0, world_size=1)
    if Path(trainer.checkpoint_dir) != Path(spec['checkpoint_output_dir']):
        raise RuntimeError('actual native trainer checkpoint directory differs')
    if type(trainer) is not NZDiagnosticTrainer or trainer.device.split(':')[0] != 'cuda':
        raise RuntimeError('unexpected diagnostic trainer or device')
    initialization = []
    init = legacy_module('pinned_initialization', spec); init_receipt = constructed['build_receipt']
    with init.pinned_native_initialization(deps.native_class, seed=spec['seed'],
        expected_path=init_receipt['initialization_reference'],
        expected_sha256=init_receipt['initialization_sha256'], on_receipt=initialization.append):
        import setup_hook
        with setup_hook._hook(trainer, metadata['checkpoint'], spec['checkpoint_sha256'], 1000,
                              'training_prefix', lambda _: (_ for _ in ()).throw(RuntimeError('prefix teacher forbidden'))) as prefix_setup_receipt:
            Trainer.setup(trainer, test_mode='test')
    model = trainer.pipeline.model
    if type(model) is not (deps.native_class if spec['arm'] == 'N' else deps.wrapper_class):
        raise RuntimeError('actual model class is not the requested reference')
    if spec['arm'] == 'Z' and getattr(model, '_vggt', None) is not None:
        raise RuntimeError('disabled wrapper unexpectedly loaded a teacher')
    if len(prefix_setup_receipt) != 1 or prefix_setup_receipt[0]['teacher_keys'] != 0:
        raise RuntimeError('training prefix setup verification missing')
    if len(initialization) != 1 or trainer._start_step != 1001:
        raise RuntimeError('initialization receipt or restored step missing')
    prefix_module = legacy_module('real_prefix_restore', spec)
    verifier = prefix_module.make_real_prefix_verifier(prefix, deps.primitives, expected_meta_sha256=row['prefix_metadata_sha256'])
    from nerfstudio.engine.callbacks import TrainingCallbackLocation
    return {'trainer': trainer, 'expected_trainer_class': NZDiagnosticTrainer,
            'expected_model_class': deps.native_class if spec['arm'] == 'N' else deps.wrapper_class,
            'prefix_verifier': verifier, 'state': deps.state,
            'before': TrainingCallbackLocation.BEFORE_TRAIN_ITERATION,
            'after': TrainingCallbackLocation.AFTER_TRAIN_ITERATION}
