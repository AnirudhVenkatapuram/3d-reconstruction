from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace
import hashlib
import sys
import tempfile
import unittest

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
sys.path.insert(0, str(BASE / 'b1_route_contract_v1'))
sys.path.insert(0, str(BASE / 'b1_derived_guide_audit_20261107'))
from check_synthetic import FakeRaster
from check_teacher_guard import Model as TeacherModel, rng, restore, digest
from route_adapter import CandidateRouteAdapter
from teacher_data_guard import install_teacher_data_guard
from map_binding import TrainMapBinding
from map_training import install_map_training, install_map_adc_guard
from test_map_training import priority_fn


class Model(TeacherModel):
    def __init__(self):
        super().__init__()
        self.strategy = SimpleNamespace(absgrad=True, key_for_gradient='means2d')
        self.step = 1
        self.param = torch.zeros(2, 2, 2, requires_grad=True)
        self.seen = None

    def get_outputs(self, camera):
        projected = self.param * 1
        projected.retain_grad()
        self.info = {'means2d': projected, 'radii': torch.ones(2, 2)}
        base = FakeRaster.apply(projected)
        return {'rgb': torch.cat((base, base[..., :1]), dim=-1),
                'background': torch.zeros(3)}

    def get_loss_dict(self, outputs, batch, metrics_dict=None):
        losses = super().get_loss_dict(outputs, batch, metrics_dict)
        losses['main_loss'] = ((outputs['rgb'] - batch['image']) ** 2).mean()
        return losses

    def step_post_backward(self, step):
        self.seen = {'absgrad': self.info['means2d'].absgrad.clone(),
                     'saliency': self.info['saliency_map'].clone()}


class CompositionTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory(); self.addCleanup(temp.cleanup)
        path = Path(temp.name) / 'a.npz'
        aligned = np.array([[0., .25], [.75, 1.]], dtype=np.float32)
        np.savez_compressed(path, aligned=aligned, shifted=np.roll(aligned, 1, 0))
        self.binding = TrainMapBinding(['a'], {'a': {'path': str(path),
             'sha256': hashlib.sha256(path.read_bytes()).hexdigest()}}, {'a': [1, 1]},
             spatial_policy='full_frame_resize_bilinear_align_corners_false')
        self.camera = SimpleNamespace(metadata={'cam_idx': 0})
        self.batch = {'image': torch.tensor([[[.1,.2,.3],[.4,.5,.6]],
                                             [[.7,.8,.9],[.3,.5,.7]]]), 'image_idx': 0}

    def setup_case(self, arm):
        model = Model()
        cb = SimpleNamespace(func=model.step_post_backward, where_to_run=['after'],
                             args=[], kwargs={}, iters=None, update_every_num_iters=1)
        dm = SimpleNamespace(train_dataset=SimpleNamespace(image_filenames=['/training/a.png']))
        trainer = SimpleNamespace(pipeline=SimpleNamespace(model=model, datamanager=dm), callbacks=[cb],
                     optimizers=SimpleNamespace(parameters={'means': object()}),
                     gradient_accumulation_steps=defaultdict(lambda: 1),
                     grad_scaler=SimpleNamespace(get_scale=lambda: 1.0))
        install_teacher_data_guard(trainer, arm, dict(train_stems=['a'], teacher_checkpoint='teacher',
                                   feature_cache_dir='cache'), rng_state=rng, restore_rng=restore,
                                   state_digest=digest)
        state, unmap = install_map_training(model, self.binding, 'aligned', priority_fn,
                            geometry_guard=lambda *_: True, strategy_guard=lambda *_: True)
        adapter = CandidateRouteAdapter(trainer, arm, 'after').install()
        return model, cb, adapter, state, unmap

    def test_all_five_routes_callback_observes_fresh_priority(self):
        results = {}
        for arm in ('C00', 'C10', 'C01', 'C11', 'CS'):
            model, cb, adapter, state, unmap = self.setup_case(arm)
            before = rng()
            output = model.get_outputs(self.camera)
            losses = model.get_loss_dict(output, self.batch)
            self.assertTrue(torch.equal(before, rng()))
            expected = model.info['saliency_map'].clone()
            sum(losses.values()).backward()
            cb.func(step=1)
            self.assertTrue(torch.equal(model.seen['saliency'], expected))
            self.assertFalse(model.seen['saliency'].requires_grad)
            self.assertEqual(state['priority_steps'], 1)
            results[arm] = (model.param.grad.clone(), model.seen['absgrad'].clone(), expected)
            adapter.uninstall(); unmap()
        for a, b in [('C00','C01'),('C10','C11'),('C10','CS')]:
            self.assertTrue(torch.equal(results[a][0], results[b][0]))
        for a, b in [('C00','C10'),('C01','C11')]:
            self.assertTrue(torch.equal(results[a][1], results[b][1]))
        for arm in results:
            self.assertTrue(torch.equal(results[arm][2], results['C00'][2]))

    def test_route_rejects_replaced_projection_and_duplicate_adc(self):
        model, cb, adapter, state, unmap = self.setup_case('C10')
        out = model.get_outputs(self.camera)
        losses = model.get_loss_dict(out, self.batch)
        sum(losses.values()).backward()
        model.get_outputs(self.camera)  # Changes the projected tensor before callback.
        with self.assertRaisesRegex(RuntimeError, 'stale route capture'):
            cb.func(step=1)
        self.assertIsNone(model.seen)

        model, cb, adapter, state, unmap = self.setup_case('C10')
        out = model.get_outputs(self.camera)
        losses = model.get_loss_dict(out, self.batch)
        sum(losses.values()).backward(); cb.func(step=1)
        with self.assertRaisesRegex(RuntimeError, 'missing or already consumed'):
            cb.func(step=1)
        adapter.uninstall(); unmap()

    def test_priority_replacement_is_a_known_unprotected_gap(self):
        model, cb, adapter, state, unmap = self.setup_case('C10')
        out = model.get_outputs(self.camera)
        losses = model.get_loss_dict(out, self.batch)
        sum(losses.values()).backward()
        # Demonstrate current absence of a map version guard: the existing
        # adapter rejects stale projected means, but not a replaced map.
        replacement = torch.full((2, 2), .123)
        model.info['saliency_map'] = replacement
        cb.func(step=1)
        self.assertTrue(torch.equal(model.seen['saliency'], replacement))
        adapter.uninstall(); unmap()

    def test_map_adc_guard_preserves_callback_and_rejects_stale_state(self):
        for issue in ('none', 'replace', 'in_place', 'wrong_step', 'new_forward'):
            model, cb, adapter, state, unmap = self.setup_case('C10')
            unguard = install_map_adc_guard(model, state, adapter)
            out = model.get_outputs(self.camera)
            losses = model.get_loss_dict(out, self.batch)
            expected = model.info['saliency_map'].clone()
            sum(losses.values()).backward()
            if issue == 'replace':
                model.info['saliency_map'] = expected.clone()
            elif issue == 'in_place':
                model.info['saliency_map'].add_(1)
            elif issue == 'wrong_step':
                model.step = 2
            elif issue == 'new_forward':
                with self.assertRaisesRegex(RuntimeError, 'previous map priority'):
                    model.get_outputs(self.camera)
            if issue in ('replace', 'in_place'):
                with self.assertRaisesRegex(RuntimeError, 'replaced or mutated'):
                    cb.func(step=1)
                self.assertIsNone(model.seen)
            elif issue == 'wrong_step':
                with self.assertRaisesRegex(RuntimeError, 'stale map priority step'):
                    cb.func(step=1)
                self.assertIsNone(model.seen)
            else:
                cb.func(step=1)
                self.assertTrue(torch.equal(model.seen['saliency'], expected))
                unguard(); adapter.uninstall(); unmap()


if __name__ == '__main__': unittest.main()
