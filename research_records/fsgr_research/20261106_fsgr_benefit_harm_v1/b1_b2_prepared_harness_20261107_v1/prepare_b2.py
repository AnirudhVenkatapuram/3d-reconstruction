"""B2 CPU construction and restore boundary candidate; setup/training blocked.

Run each row in a fresh process with CUDA hidden. No job submission, model
setup, checkpoint deserialization, GPU correctness or scientific fit occurs.
The draft B2 specification is NOT a release. This candidate cannot release it.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
BASE = ROOT.parent
LEGACY = BASE.parent / '20261106_understanding_allocation_v1/u1/source_worker/u2_integrated_guard_v18'
DRAFT = BASE / 'b1_route_contract_v1/B2_SPEC_DRAFT_20261107.json'
DRAFT_SHA = 'cc787e40f8011700f52f751ce0ccf4d5b2c894bcac9b1a04c96b1485af5b84ee'
LEGACY_MANIFEST_SHA = '75bb0c10578ca92a133ccffb0763aa8adc9956739aaa84c8c7474cc8d0022b88'


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def prepare(capture, seed, arm):
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '':
        raise RuntimeError('CUDA must be explicitly hidden')
    if capture not in ('t02', 't04') or type(seed) is not int or seed not in (42, 43):
        raise ValueError('unsupported B2 capture or seed')
    if arm not in ('N', 'Z', 'C00', 'C10', 'C01', 'C11'):
        raise ValueError('unsupported B2 arm')
    if sha(DRAFT) != DRAFT_SHA:
        raise RuntimeError('B2 draft identity changed; prospective review required')
    spec = json.loads(DRAFT.read_text())
    if spec['status'] != 'DRAFT_NOT_FROZEN_NOT_RELEASED' or spec['release'] != 'NONE':
        raise RuntimeError('unexpected draft status')
    if sha(LEGACY / 'SOURCE_PIN.json') != LEGACY_MANIFEST_SHA:
        raise RuntimeError('legacy source manifest changed')
    import torch
    if torch.cuda.is_available():
        raise RuntimeError('CUDA unexpectedly available')
    sys.path.insert(0, str(LEGACY))
    from campaign_worker import task_row
    from integrated_driver import prepare as legacy_prepare
    from pinned_driver import load_runtime_dependencies, validate_source_plan
    from real_prefix_restore import make_real_prefix_verifier
    legacy_arm = arm if arm in ('N', 'Z') else 'F'
    row = task_row(capture, seed, 0, legacy_arm)
    old = legacy_prepare(row, snapshot_dir=LEGACY, expected_manifest_sha=LEGACY_MANIFEST_SHA)
    config = old.config
    prefix = Path(row['prefixdir'])
    meta = json.loads((prefix / 'paired_prefix.json').read_text())
    if sha(prefix / 'paired_prefix.json') != row['prefix_metadata_sha256']:
        raise RuntimeError('prefix metadata identity mismatch')
    if meta.get('step') != 1000 or meta.get('next_step') != 1001:
        raise RuntimeError('prefix does not start B2 at step 1001')
    if sha(meta['checkpoint']) != meta['checkpoint_sha256'] or sha(prefix / 'sidecar.pt') != meta['sidecar_sha256']:
        raise RuntimeError('checkpoint or sidecar hash mismatch')
    if Path(config.load_checkpoint).resolve() != Path(meta['checkpoint']).resolve():
        raise RuntimeError('trainer config checkpoint does not match source prefix')
    model = config.pipeline.model
    if config.mixed_precision is not False or config.use_grad_scaler is not False:
        raise RuntimeError('legacy precision configuration differs from prepared recipe')
    if config.machine.seed != seed or config.max_num_iterations != 28999:
        raise RuntimeError('seed or training range differs from B2 draft')
    if not model.use_absgrad:
        raise RuntimeError('B2 requires native absgrad')
    if arm in ('N', 'Z'):
        if arm == 'Z' and (model.enable_perceptual_loss or model.beta != 0 or model.saliency_weighted_l1):
            raise RuntimeError('Z guidance is not disabled')
    else:
        expected = {'enable_perceptual_loss': True, 'beta': 1e-5,
                    'perceptual_target_source': 'matched_gt', 'perceptual_token_layer': -1,
                    'perceptual_render_size': 518, 'perceptual_every_n_steps': 1,
                    'saliency_weighted_l1': False, 'densify_saliency_lambda': 0.0}
        if any(getattr(model, k, None) != v for k, v in expected.items()):
            raise RuntimeError('model feature configuration differs from B2 draft')
        if not model.feature_cache_dir or not model.vggt_checkpoint:
            raise RuntimeError('feature cache and teacher paths required')
    # Never reuse the old task's output location, including on future changes.
    config.output_dir = ROOT / 'NOT_RELEASED_OUTPUT' / capture / str(seed) / arm
    original_trainer = old.trainer_class.__bases__[0]
    class B2PausedTrainer(original_trainer):
        def setup(self, *args, **kwargs):
            raise RuntimeError('NOT RELEASED: B2 trainer setup blocked')
        def train_iteration(self, *args, **kwargs):
            raise RuntimeError('NOT RELEASED: B2 training blocked')
        def train(self, *args, **kwargs):
            raise RuntimeError('NOT RELEASED: B2 training blocked')
    config._target = B2PausedTrainer
    blocked = []
    for name in ('setup', 'train_iteration', 'train'):
        try:
            getattr(B2PausedTrainer, name)(None)
        except RuntimeError as exc:
            if not str(exc).startswith('NOT RELEASED:'):
                raise
            blocked.append(name)
        else:
            raise RuntimeError('hard block failed: ' + name)
    source_root = validate_source_plan(row['source_plan'], row['source_plan_sha256'])
    deps = load_runtime_dependencies(source_root)
    verifier = make_real_prefix_verifier(prefix, deps.primitives, expected_meta_sha256=row['prefix_metadata_sha256'])
    info = {'capture': capture, 'seed': seed, 'arm': arm, 'status': 'CPU_PREPARED_NOT_RELEASED',
            'b2_draft_sha256': DRAFT_SHA, 'prefix_metadata_sha256': row['prefix_metadata_sha256'],
            'checkpoint_sha256': meta['checkpoint_sha256'], 'sidecar_sha256': meta['sidecar_sha256'],
            'legacy_source_plan_sha256': row['source_plan_sha256'],
            'legacy_manifest_sha256': LEGACY_MANIFEST_SHA, 'teacher_cache_hash_verified_live': False,
            'mixed_precision': config.mixed_precision, 'use_grad_scaler': config.use_grad_scaler,
            'hard_block_tests': blocked,
            'restore_run': False, 'trainer_setup': False, 'scientific_fit': False}
    return config, B2PausedTrainer, verifier, info


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--capture', choices=('t02', 't04'), required=True)
    parser.add_argument('--seed', choices=(42, 43), type=int, required=True)
    parser.add_argument('--arm', choices=('N', 'Z', 'C00', 'C10', 'C01', 'C11'), required=True)
    args = parser.parse_args()
    _, _, _, receipt = prepare(args.capture, args.seed, args.arm)
    print(json.dumps(receipt, sort_keys=True))
