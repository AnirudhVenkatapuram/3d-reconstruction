"""CPU fake teacher/raster with actual pinned gsplat/Nerfstudio callbacks."""
from collections import defaultdict
from pathlib import Path
import json
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import torch
from gsplat.strategy.default import DefaultStrategy
from nerfstudio.engine.callbacks import TrainingCallback, TrainingCallbackLocation as L
import durable
import resource_guard
from control_scope import controlled_trainer

sys.path.append(str(Path(__file__).resolve().parent.parent / 'b1_route_contract_v1'))
from check_synthetic import FakeRaster
from check_teacher_guard import Model as TeacherModel, rng, restore, digest

TASK = 'B2_t02_s42_r0_C10_off_splatfacto_vggt'


class Model(TeacherModel):
    def __init__(self):
        super().__init__()
        self.config.max_gaussians = 0
        self._using_feature_strategy = False
        self.strategy = DefaultStrategy(absgrad=True, key_for_gradient='means2d')
        self.gauss_params = {'means': torch.nn.Parameter(torch.zeros(2, 3))}
        self.strategy_state = {'grad2d': torch.zeros(2), 'count': torch.zeros(2), 'scene_scale': 1.}
        self.optimizers = {}
        self.step = 1
    def get_loss_dict(self, outputs, batch, metrics_dict=None):
        losses = super().get_loss_dict(outputs, batch, metrics_dict)
        losses['main_loss'] = ((outputs['rgb'] - batch['image']) ** 2).mean()
        return losses
    def step_post_backward(self, step):
        self.strategy.step_post_backward(self.gauss_params, self.optimizers, self.strategy_state,
                                         step, self.info, packed=False)


def setup():
    model = Model()
    cb = TrainingCallback([L.AFTER_TRAIN_ITERATION], model.step_post_backward)
    dm = SimpleNamespace(train_dataset=SimpleNamespace(image_filenames=['/training/a.png']))
    trainer = SimpleNamespace(pipeline=SimpleNamespace(model=model, datamanager=dm), callbacks=[cb],
        optimizers=SimpleNamespace(parameters={'means': object()}),
        gradient_accumulation_steps=defaultdict(lambda: 1), grad_scaler=SimpleNamespace(get_scale=lambda: 1.))
    sources = dict(train_stems=['a'], teacher_checkpoint='teacher', feature_cache_dir='cache')
    kwargs = dict(task_id=TASK, rng_state=rng, restore_rng=restore, state_digest=digest,
        restored_receipt={'component_digests_verified': True, 'first_rgb_verified': True, 'first_photo_loss_verified': True},
        expected_model_class=Model, after_location=L.AFTER_TRAIN_ITERATION, atol=0., rtol=0.)
    return trainer, sources, kwargs


class IntegrationTest(unittest.TestCase):
    def test_guard_teacher_route_and_actual_adc_callback(self):
        trainer, sources, kw = setup()
        model = trainer.pipeline.model
        with tempfile.TemporaryDirectory() as td:
            with durable.resource_sinks(td) as (abort, event):
                with controlled_trainer(trainer, 'C10', sources, abort_sink=abort, event_sink=event, **kw):
                    for cb in trainer.callbacks: cb.run_callback_at_location(1, location=L.BEFORE_TRAIN_ITERATION)
                    p = torch.zeros(2, 2, 2, requires_grad=True)
                    projected = p * 1
                    projected.retain_grad()
                    model.info = {'means2d': projected, 'radii': torch.ones(2, 2), 'width': 2, 'height': 2,
                                  'n_cameras': 2, 'gaussian_ids': torch.arange(2)}
                    base = FakeRaster.apply(projected)
                    outputs = {'rgb': torch.cat((base, base[..., :1]), dim=-1), 'background': torch.zeros(3)}
                    losses = model.get_loss_dict(outputs, {'image': torch.ones(2, 2, 3), 'image_idx': 0})
                    sum(losses.values()).backward()
                    for cb in trainer.callbacks: cb.run_callback_at_location(1, location=L.AFTER_TRAIN_ITERATION)
            rows = [json.loads(line) for line in (Path(td) / 'resource_events.jsonl').read_text().splitlines()]
            self.assertEqual([row['operation'] for row in rows], ['before_iteration', 'before_adc', 'after_adc'])
            self.assertGreater(model.strategy_state['grad2d'].sum().item(), 0.)
            self.assertFalse((Path(td) / 'resource_abort.json').exists())
            self.assertEqual(len(trainer.callbacks), 1)
            self.assertNotIn('get_loss_dict', vars(model))

    def test_resource_abort_persists_before_teacher(self):
        trainer, sources, kw = setup()
        with tempfile.TemporaryDirectory() as td, patch.object(resource_guard, 'LIMIT', 1):
            with self.assertRaises(resource_guard.ResourceAbort):
                with durable.resource_sinks(td) as (abort, event):
                    with controlled_trainer(trainer, 'C10', sources, abort_sink=abort, event_sink=event, **kw):
                        for cb in trainer.callbacks: cb.run_callback_at_location(1, location=L.BEFORE_TRAIN_ITERATION)
            marker = json.loads((Path(td) / 'resource_abort.json').read_text())
            self.assertEqual(marker['status'], 'RESOURCE_ABORT')
            self.assertFalse(marker['algorithmic_count_cap'])
            self.assertIsNone(trainer.pipeline.model._vggt)
            self.assertEqual(len(trainer.callbacks), 1)

    def test_exclusive_receipts(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / 'receipt.json'
            durable.write_once(path, {'a': 1})
            with self.assertRaises(FileExistsError): durable.write_once(path, {'a': 2})
            self.assertEqual(json.loads(path.read_text()), {'a': 1})


if __name__ == '__main__': unittest.main()
