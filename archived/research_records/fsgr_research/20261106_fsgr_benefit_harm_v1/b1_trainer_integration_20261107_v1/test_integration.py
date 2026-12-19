"""CPU-only scope checks; fake model and raster, no trainer or GPU execution."""
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace
import sys
import unittest
import torch

sys.path.append(str(Path(__file__).resolve().parent.parent / 'b1_route_contract_v1'))
from check_composed_guard import Model
from check_synthetic import FakeRaster
from check_teacher_guard import rng, restore, digest
from integration import installed_controls
from nerfstudio.engine.callbacks import TrainingCallback, TrainingCallbackLocation


def setup():
    model = Model()
    cb = TrainingCallback([TrainingCallbackLocation.AFTER_TRAIN_ITERATION], model.step_post_backward)
    trainer = SimpleNamespace(pipeline=SimpleNamespace(model=model,
        datamanager=SimpleNamespace(train_dataset=SimpleNamespace(image_filenames=['/training/a.png']))),
        callbacks=[cb], optimizers=SimpleNamespace(parameters={'means': object()}),
        gradient_accumulation_steps=defaultdict(lambda: 1),
        grad_scaler=SimpleNamespace(get_scale=lambda: 1.0))
    sources = dict(train_stems=['a'], teacher_checkpoint='teacher', feature_cache_dir='cache')
    kw = dict(rng_state=rng, restore_rng=restore, state_digest=digest,
        restored_receipt=dict(component_digests_verified=True, first_rgb_verified=True,
                              first_photo_loss_verified=True),
        expected_model_class=Model, after_location=TrainingCallbackLocation.AFTER_TRAIN_ITERATION)
    return trainer, sources, kw


class IntegrationTest(unittest.TestCase):
    def test_five_routes_real_callback_type(self):
        results = {}
        for arm in ('C00', 'C10', 'C01', 'C11', 'CS'):
            trainer, sources, kw = setup()
            model, cb = trainer.pipeline.model, trainer.callbacks[0]
            original_callback = cb.func
            with installed_controls(trainer, arm, sources, **kw):
                param = torch.zeros(2, 2, 2, requires_grad=True)
                projected = param * 1
                projected.retain_grad()
                model.info = {'means2d': projected, 'radii': torch.ones(2, 2)}
                base = FakeRaster.apply(projected)
                outputs = {'rgb': torch.cat((base, base[..., :1]), dim=-1), 'background': torch.zeros(3)}
                losses = model.get_loss_dict(outputs, {'image': torch.ones(2, 2, 3), 'image_idx': 0})
                sum(losses.values()).backward()
                cb.run_callback_at_location(1, location=TrainingCallbackLocation.AFTER_TRAIN_ITERATION)
                results[arm] = (param.grad.clone(), model.seen.clone())
            self.assertEqual(cb.func, original_callback)
            self.assertFalse(any(n in vars(model) for n in ('get_loss_dict', '_maybe_load_vggt', '_render_perceptual_tokens')))
        self.assertTrue(torch.equal(results['C00'][0], results['C01'][0]))
        self.assertTrue(torch.equal(results['C10'][0], results['C11'][0]))
        self.assertTrue(torch.equal(results['C10'][0], results['CS'][0]))
        self.assertFalse(torch.equal(results['C00'][0], results['C10'][0]))
        self.assertTrue(torch.equal(results['C00'][1], results['C10'][1]))
        self.assertTrue(torch.equal(results['C01'][1], results['C11'][1]))
        self.assertFalse(torch.equal(results['C00'][1], results['C01'][1]))

    def test_missing_restore_fails_before_install(self):
        trainer, sources, kw = setup()
        kw['restored_receipt'] = {}
        with self.assertRaisesRegex(RuntimeError, 'restored state'):
            with installed_controls(trainer, 'C10', sources, **kw): pass
        self.assertNotIn('get_loss_dict', vars(trainer.pipeline.model))

    def test_partial_install_is_cleaned_up(self):
        trainer, sources, kw = setup()
        trainer.pipeline.model.strategy.absgrad = False
        with self.assertRaisesRegex(RuntimeError, 'absgrad'):
            with installed_controls(trainer, 'C10', sources, **kw): pass
        self.assertFalse(any(n in vars(trainer.pipeline.model) for n in ('get_loss_dict', '_maybe_load_vggt', '_render_perceptual_tokens')))

    def test_scaler_change_aborts_and_removes_hooks(self):
        trainer, sources, kw = setup()
        model, cb = trainer.pipeline.model, trainer.callbacks[0]
        original_callback = cb.func
        scaler = SimpleNamespace(value=1.0)
        trainer.grad_scaler = SimpleNamespace(get_scale=lambda: scaler.value)
        with self.assertRaisesRegex(RuntimeError, 'gradient scaler changed'):
            with installed_controls(trainer, 'C10', sources, **kw):
                param = torch.zeros(2, 2, 2, requires_grad=True)
                projected = param * 1
                projected.retain_grad()
                model.info = {'means2d': projected, 'radii': torch.ones(2, 2)}
                base = FakeRaster.apply(projected)
                outputs = {'rgb': torch.cat((base, base[..., :1]), dim=-1), 'background': torch.zeros(3)}
                losses = model.get_loss_dict(outputs, {'image': torch.ones(2, 2, 3), 'image_idx': 0})
                sum(losses.values()).backward()
                scaler.value = 2.0
                cb.run_callback_at_location(1, location=TrainingCallbackLocation.AFTER_TRAIN_ITERATION)
        self.assertEqual(cb.func, original_callback)
        self.assertNotIn('get_loss_dict', vars(model))


if __name__ == '__main__': unittest.main()
