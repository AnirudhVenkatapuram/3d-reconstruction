"""B2 real-setup provider candidate. No release and no execution permitted.

Fresh native Trainer.setup is paired with the historical, hash-pinned prefix
verifier. The probe calls that verifier *after* this provider returns. An
independently reviewed source version must resolve every receipt gap before
either this provider or the separately blocked one-step probe can be released.
"""
import inspect
import json
from pathlib import Path

PROVIDER_IMPLEMENTATION_READY = False
BASE = Path(__file__).resolve().parents[1]
LEGACY = BASE.parent / '20261106_understanding_allocation_v1/u1/source_worker/u2_integrated_guard_v18'
LEGACY_MANIFEST_SHA = '75bb0c10578ca92a133ccffb0763aa8adc9956739aaa84c8c7474cc8d0022b88'


def validate_recipe(config, spec):
    """Fail-closed selected B2 draft recipe assertions; not a full config lock."""
    if spec['arm'] not in ('C00', 'C10', 'C01', 'C11') or spec['context'] != 'off':
        raise RuntimeError('provider permits map-off controlled feature arms only')
    if config.machine.seed != spec['seed'] or config.max_num_iterations != 28999:
        raise RuntimeError('wrong seed or training range')
    if config.mixed_precision is not False or config.use_grad_scaler is not False:
        raise RuntimeError('mixed precision or scaler differs')
    model = config.pipeline.model
    expected = {'enable_perceptual_loss': True, 'beta': 1e-5, 'use_absgrad': True,
                'perceptual_target_source': 'matched_gt', 'perceptual_token_layer': -1,
                'perceptual_render_size': 518, 'perceptual_every_n_steps': 1,
                'saliency_weighted_l1': False, 'densify_saliency_lambda': 0.0,
                'max_gaussians': 0}
    if any(getattr(model, name, None) != value for name, value in expected.items()):
        raise RuntimeError('model settings disagree with B2 draft')
    if not model.feature_cache_dir or not model.vggt_checkpoint:
        raise RuntimeError('teacher and token-bearing cache paths required')


def build_config(config, output):
    """Copy a constructed native config and assign the diagnostic target; no trainer setup."""
    import copy
    from nerfstudio.engine.trainer import Trainer
    if config._target is not Trainer:raise RuntimeError('native trainer target differs')
    result=copy.deepcopy(config)
    if result._target is not Trainer:raise RuntimeError('copied trainer target differs')
    class B2DiagnosticTrainer(Trainer):
        def train(self, *args, **kwargs):raise RuntimeError('diagnostic trainer cannot train')
        def train_iteration(self, *args, **kwargs):raise RuntimeError('ordinary training is blocked')
    result._target=B2DiagnosticTrainer
    result.output_dir=Path(output)
    return result

def build(spec):
    """Set up a trainer for one diagnostic iteration after future release.

    This function remains unconditionally blocked in this snapshot. The
    prospective spec must pin its own path, the master receipt path, and a new
    job-specific setup output directory contained by the pinned output root.
    This function performs model setup only; restoration happens in the probe.
    """
    if not PROVIDER_IMPLEMENTATION_READY:
        raise RuntimeError('NOT RELEASED: provider setup/resource review incomplete')
    import release_gate
    checked, _ = release_gate.check(spec['master_receipt_path'], spec['spec_path'])
    if checked != spec:
        raise RuntimeError('caller spec differs from approved on-disk spec')
    output_root = Path(spec['setup_output_root']).resolve(strict=True)
    output = Path(spec['setup_output_dir']).resolve()
    if not output.is_relative_to(output_root) or output == output_root or output.exists():
        raise RuntimeError('setup output must be a fresh child of approved root')
    from legacy_bridge import construct_in_subprocess, legacy_module, runtime_dependencies
    config, constructed = construct_in_subprocess(spec)
    row = constructed['row']
    validate_recipe(config, spec)
    audited_sources = legacy_module('audited_sources', spec)
    sources = audited_sources.load_audited_sources(spec['capture'])
    from runtime_binding import load_catalog
    catalog_path = Path(spec['input_catalog_path']).resolve(strict=True)
    if spec['source_and_input_sha256'].get(str(catalog_path)) != spec['input_catalog_sha256']:
        raise RuntimeError('input binding catalog is not source/input locked')
    input_catalog = load_catalog(catalog_path, spec['input_catalog_sha256'], spec['capture'], require_byte_audit=True)
    if set(input_catalog['train']) != set(sources['train_stems']):
        raise RuntimeError('binding catalog and audited source training stems differ')
    prefix = Path(row['prefixdir'])
    meta_path = prefix / 'paired_prefix.json'
    if release_gate.sha256(meta_path) != row['prefix_metadata_sha256']:
        raise RuntimeError('prefix metadata changed')
    meta = json.loads(meta_path.read_text())
    if meta.get('step') != 1000 or meta.get('next_step') != 1001:
        raise RuntimeError('unexpected prefix step')
    if meta.get('checkpoint_sha256') != spec['checkpoint_sha256'] or meta.get('sidecar_sha256') != spec['sidecar_sha256']:
        raise RuntimeError('approved prefix hashes differ')
    if release_gate.sha256(meta['checkpoint']) != spec['checkpoint_sha256'] or release_gate.sha256(prefix / 'sidecar.pt') != spec['sidecar_sha256']:
        raise RuntimeError('prefix contents differ from approved hashes')
    deps = runtime_dependencies(spec)
    from nerfstudio.engine.trainer import Trainer
    from fsgr.feature_cache import FeatureCache
    from fsgr.vggt_backbone import ensure_vggt_importable
    ensure_vggt_importable(config.pipeline.model.vggt_path)
    from vggt.models.vggt import VGGT
    for cls in (FeatureCache, VGGT):
        source_path = inspect.getsourcefile(cls)
        if not source_path:
            raise RuntimeError('cannot locate teacher/cache implementation source')
        source_path = str(Path(source_path).resolve())
        if spec['source_and_input_sha256'].get(source_path) != release_gate.sha256(source_path):
            raise RuntimeError('teacher/cache implementation is not source locked')
    if config._target is not Trainer or deps.Trainer is not Trainer:
        raise RuntimeError('native trainer class identity differs')
    config = build_config(config, output)
    B2DiagnosticTrainer = config._target
    from config_lock import verify_live_config
    import layout
    layout.validate_config(config, spec)
    verify_live_config(config, spec)
    # The pinned initializer reproduces the historical random ledger and
    # restores its scoped RNG behavior; all state is later restored by verifier.
    initialization = []
    trainer = config.setup(local_rank=0, world_size=1)
    if Path(trainer.checkpoint_dir) != Path(spec['checkpoint_output_dir']):
        raise RuntimeError('actual native trainer checkpoint directory differs')
    if type(trainer) is not B2DiagnosticTrainer or trainer.device.split(':')[0] != 'cuda':
        raise RuntimeError('trainer is not the expected GPU diagnostic class')
    init_module = legacy_module('pinned_initialization', spec)
    init_receipt = constructed['build_receipt']
    with init_module.pinned_native_initialization(deps.native_class, seed=spec['seed'],
            expected_path=init_receipt['initialization_reference'],
            expected_sha256=init_receipt['initialization_sha256'], on_receipt=initialization.append):
        import setup_hook
        with setup_hook._hook(trainer, metadata['checkpoint'], spec['checkpoint_sha256'], 1000,
                              'training_prefix', lambda _: (_ for _ in ()).throw(RuntimeError('prefix teacher forbidden'))) as prefix_setup_receipt:
            Trainer.setup(trainer, test_mode='test')
    if len(prefix_setup_receipt) != 1 or prefix_setup_receipt[0]['teacher_keys'] != 0:
        raise RuntimeError('training prefix setup verification missing')
    if len(initialization) != 1 or trainer._start_step != 1001:
        raise RuntimeError('native initialization receipt or restored step missing')
    if str(config.pipeline.model.feature_cache_dir) != str(sources['feature_cache_dir']):
        raise RuntimeError('configured feature cache differs from audited source')
    if str(config.pipeline.model.vggt_checkpoint) != str(sources['teacher_checkpoint']):
        raise RuntimeError('configured teacher differs from audited source')
    prefix_module = legacy_module('real_prefix_restore', spec)
    verifier = prefix_module.make_real_prefix_verifier(prefix, deps.primitives, expected_meta_sha256=row['prefix_metadata_sha256'])
    state = deps.state
    from nerfstudio.engine.callbacks import TrainingCallbackLocation
    return {'trainer': trainer, 'expected_trainer_class': B2DiagnosticTrainer,
            'expected_model_class': deps.wrapper_class, 'prefix_verifier': verifier,
            'state': state, 'sources': sources,
            'input_catalog': input_catalog,
            'expected_cache_class': FeatureCache, 'expected_teacher_class': VGGT,
            'before': TrainingCallbackLocation.BEFORE_TRAIN_ITERATION,
            'after': TrainingCallbackLocation.AFTER_TRAIN_ITERATION,
            'initialization_receipt': initialization[0]}
