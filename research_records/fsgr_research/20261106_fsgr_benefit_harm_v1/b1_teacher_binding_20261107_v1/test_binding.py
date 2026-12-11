"""Synthetic CPU fixture; no real teacher, renderer, Slurm or training."""
import json
from collections import defaultdict
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
import torch
from catalog import sha, stat_signature, write_once
from runtime_binding import bound_training_inputs, load_catalog
from verify_bytes import verify_catalog
from control_scope import controlled_trainer
import durable
from gsplat.strategy.default import DefaultStrategy
from nerfstudio.engine.callbacks import TrainingCallback, TrainingCallbackLocation as L

sys.path.append(str(Path(__file__).resolve().parent.parent/'b1_route_contract_v1'))
from check_teacher_guard import Model as TeacherModel, rng, restore, digest
from check_synthetic import FakeRaster


class Cache:
    def __init__(self, root, path):
        self.root = root; self.entry = SimpleNamespace(stem='a', npz_path=path); self._entries = {'a': self.entry}
    def entries(self): return [self.entry]
    def __contains__(self, stem): return stem == self.entry.stem


class Model:
    def __init__(self, root):
        self.config = SimpleNamespace(vggt_checkpoint=str(root/'teacher'))
        self._feature_cache = Cache(root/'cache', root/'cache/a.npz')
        self._idx_to_stem = {0: 'a'}; self._vggt = None
        self.bad_shape = False
    def _lookup_guide(self, idx):
        return SimpleNamespace(tokens=torch.ones(1 if self.bad_shape else 2, 3)), 'a'
    def _maybe_load_vggt(self):
        if self._vggt is None:
            self._vggt = torch.nn.Linear(3, 3).eval().requires_grad_(False)
        return self._vggt


def fixture(root):
    for directory in ('image', 'cache', 'teacher'): (root/directory).mkdir()
    for path, data in [('image/a.png', b'image'), ('cache/a.npz', b'guide'),
                       ('teacher/config.json', b'config'), ('teacher/model.safetensors', b'weights')]:
        (root/path).write_bytes(data)
    row = {'image': stat_signature(root/'image/a.png'), 'image_sha256_from_audit': sha(root/'image/a.png'),
           'guide': stat_signature(root/'cache/a.npz'), 'guide_sha256_from_audit': sha(root/'cache/a.npz'),
           'tokens_shape': [2, 3]}
    teacher = {name: {'file': stat_signature(root/'teacher'/name), 'sha256_from_audit': sha(root/'teacher'/name)}
               for name in ('config.json', 'model.safetensors')}
    catalog = {'schema': 'B2_BINDING_CATALOG_DRAFT_V1', 'scene': 't02', 'new_input_bytes_rehashed': False,
               'train': {'a': row}, 'heldout_stems': ['b'], 'cache_dir': str((root/'cache').resolve()),
               'teacher_snapshot': str((root/'teacher').resolve()), 'teacher_files': teacher}
    model = Model(root)
    trainer = SimpleNamespace(pipeline=SimpleNamespace(model=model,
        datamanager=SimpleNamespace(train_dataset=SimpleNamespace(image_filenames=[root/'image/a.png']))))
    return catalog, trainer


def bind(trainer, catalog):
    return bound_training_inputs(trainer, catalog, expected_cache_class=Cache, expected_teacher_class=torch.nn.Linear)


class BindingTest(unittest.TestCase):
    def test_bind_and_cleanup(self):
        with tempfile.TemporaryDirectory() as td:
            catalog, trainer = fixture(Path(td)); model = trainer.pipeline.model
            with bind(trainer, catalog) as receipt:
                guide, stem = model._lookup_guide(0)
                self.assertEqual((stem, list(guide.tokens.shape)), ('a', [2, 3]))
                teacher = model._maybe_load_vggt()
                self.assertFalse(teacher.training)
                self.assertEqual(receipt['training_cameras'], 1)
            self.assertNotIn('_lookup_guide', vars(model))
            self.assertNotIn('_maybe_load_vggt', vars(model))

    def test_camera_index_mapping_and_token_shape_refused(self):
        with tempfile.TemporaryDirectory() as td:
            catalog, trainer = fixture(Path(td)); model = trainer.pipeline.model
            model._idx_to_stem = {0: 'b'}
            with self.assertRaisesRegex(RuntimeError, 'camera-to-stem'):
                with bind(trainer, catalog): pass
            model._idx_to_stem = {0: 'a'}
            with bind(trainer, catalog):
                with self.assertRaisesRegex(RuntimeError, 'camera index'): model._lookup_guide(True)
                model.bad_shape = True
                with self.assertRaisesRegex(RuntimeError, 'unexpected shape'): model._lookup_guide(0)

    def test_cache_swap_and_teacher_file_mutation_refused(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td); catalog, trainer = fixture(root); model = trainer.pipeline.model
            (root/'cache/b.npz').write_bytes(b'other')
            model._feature_cache.entry.npz_path = root/'cache/b.npz'
            with self.assertRaisesRegex(RuntimeError, 'entry path'):
                with bind(trainer, catalog): pass
            model._feature_cache.entry.npz_path = root/'cache/a.npz'
            with bind(trainer, catalog):
                (root/'teacher/config.json').write_bytes(b'modified')
                with self.assertRaisesRegex(RuntimeError, 'metadata changed'): model._maybe_load_vggt()
                self.assertIsNone(model._vggt)

    def test_draft_fails_release_and_byte_audit_refuses_tampering(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td); catalog, _ = fixture(root)
            draft = root/'draft.json'; write_once(draft, catalog)
            with self.assertRaisesRegex(RuntimeError, 'metadata only'):
                load_catalog(draft, sha(draft), 't02')
            verified, count = verify_catalog(catalog, cached_hashes={})
            self.assertTrue(verified['new_input_bytes_rehashed']); self.assertEqual(count, 4)
            (root/'cache/a.npz').write_bytes(b'wrong')
            with self.assertRaises(RuntimeError): verify_catalog(catalog, cached_hashes={})

    def test_runtime_cache_and_teacher_replacement_refused(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td); catalog, trainer = fixture(root); model = trainer.pipeline.model
            with bind(trainer, catalog):
                model._feature_cache._entries['a'] = SimpleNamespace(stem='a', npz_path=root/'cache/a.npz')
                with self.assertRaisesRegex(RuntimeError, 'entry object changed'): model._lookup_guide(0)
        with tempfile.TemporaryDirectory() as td:
            catalog, trainer = fixture(Path(td)); model = trainer.pipeline.model
            with bind(trainer, catalog):
                model._maybe_load_vggt()
                model._vggt = torch.nn.Linear(3, 3).eval().requires_grad_(False)
                with self.assertRaisesRegex(RuntimeError, 'instance changed'): model._maybe_load_vggt()

    def test_wrong_cache_or_teacher_class_refused(self):
        with tempfile.TemporaryDirectory() as td:
            catalog, trainer = fixture(Path(td))
            with self.assertRaisesRegex(RuntimeError, 'token cache root'):
                with bound_training_inputs(trainer, catalog, expected_cache_class=dict,
                                           expected_teacher_class=torch.nn.Linear): pass
            with bound_training_inputs(trainer, catalog, expected_cache_class=Cache,
                                       expected_teacher_class=torch.nn.Identity):
                with self.assertRaisesRegex(RuntimeError, 'expected frozen eval teacher'):
                    trainer.pipeline.model._maybe_load_vggt()

    def test_composition_with_teacher_route_and_actual_callback_types(self):
        class ComposedModel(TeacherModel):
            def __init__(self, root):
                super().__init__()
                self.config.vggt_checkpoint = str(root/'teacher')
                self.config.feature_cache_dir = str(root/'cache')
                self.config.max_gaussians = 0
                self._using_feature_strategy = False
                self._feature_cache = Cache(root/'cache', root/'cache/a.npz')
                self._idx_to_stem = {0: 'a'}
                self.strategy = DefaultStrategy(absgrad=True, key_for_gradient='means2d')
                self.gauss_params = {'means': torch.nn.Parameter(torch.zeros(2, 3))}
                self.strategy_state = {'grad2d': torch.zeros(2), 'count': torch.zeros(2), 'scene_scale': 1.}
                self.optimizers = {}; self.step = 1
            def _lookup_guide(self, idx):
                return SimpleNamespace(tokens=torch.ones(2, 3)), 'a'
            def get_loss_dict(self, outputs, batch, metrics_dict=None):
                losses = super().get_loss_dict(outputs, batch, metrics_dict)
                losses['main_loss'] = ((outputs['rgb'] - batch['image']) ** 2).mean()
                return losses
            def step_post_backward(self, step):
                self.strategy.step_post_backward(params=self.gauss_params, optimizers=self.optimizers,
                    state=self.strategy_state, step=step, info=self.info, packed=False)
        with tempfile.TemporaryDirectory() as td:
            root = Path(td); catalog, _ = fixture(root); model = ComposedModel(root)
            cb = TrainingCallback([L.AFTER_TRAIN_ITERATION], model.step_post_backward)
            trainer = SimpleNamespace(pipeline=SimpleNamespace(model=model, datamanager=SimpleNamespace(
                    train_dataset=SimpleNamespace(image_filenames=[root/'image/a.png']))),
                callbacks=[cb], optimizers=SimpleNamespace(parameters={'means': object()}),
                gradient_accumulation_steps=defaultdict(lambda: 1), grad_scaler=SimpleNamespace(get_scale=lambda: 1.))
            sources = dict(train_stems=['a'], teacher_checkpoint=str(root/'teacher'), feature_cache_dir=str(root/'cache'))
            restored = {'component_digests_verified': True, 'first_rgb_verified': True, 'first_photo_loss_verified': True}
            output = root/'output'; output.mkdir()
            with durable.resource_sinks(output) as (abort, event):
                with controlled_trainer(trainer, 'C10', sources, task_id='B2_t02_s42_r0_C10_off_splatfacto_vggt',
                        abort_sink=abort, event_sink=event, rng_state=rng, restore_rng=restore,
                        state_digest=digest, restored_receipt=restored, expected_model_class=ComposedModel,
                        after_location=L.AFTER_TRAIN_ITERATION, atol=0., rtol=0., input_catalog=catalog,
                        expected_cache_class=Cache, expected_teacher_class=torch.nn.Linear):
                    for callback in trainer.callbacks: callback.run_callback_at_location(1, location=L.BEFORE_TRAIN_ITERATION)
                    model._last_guide, model._last_stem = model._lookup_guide(0)
                    p = torch.zeros(2, 2, 2, requires_grad=True); projected = p * 1; projected.retain_grad()
                    model.info = {'means2d': projected, 'radii': torch.ones(2, 2), 'width': 2, 'height': 2,
                                  'n_cameras': 2, 'gaussian_ids': torch.arange(2)}
                    x = FakeRaster.apply(projected)
                    outputs = {'rgb': torch.cat((x, x[..., :1]), dim=-1), 'background': torch.zeros(3)}
                    losses = model.get_loss_dict(outputs, {'image': torch.ones(2, 2, 3), 'image_idx': 0})
                    sum(losses.values()).backward()
                    for callback in trainer.callbacks: callback.run_callback_at_location(1, location=L.AFTER_TRAIN_ITERATION)
            self.assertGreater(model.strategy_state['grad2d'].sum().item(), 0)
            self.assertEqual(len(trainer.callbacks), 1)


if __name__ == '__main__': unittest.main()
