import hashlib
import importlib.util
from pathlib import Path
import sys
import tempfile
import types
import unittest

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'b1_derived_guide_audit_20261107'))
from map_binding import TrainMapBinding
from map_training import install_map_training

SOURCE = Path(__file__).resolve().parents[4] / 'github/jhapl-nerf/fsgr/fsgr/research/attention_priority.py'
spec = importlib.util.spec_from_file_location('priority_under_test', SOURCE)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
priority_fn = module.attention_error_priority


class Model:
    def __init__(self):
        self.training = True
        self._last_stem = 'image_1'
        self.info = {}
        self.pred = torch.zeros((4, 5, 3), requires_grad=True)
        self.loss_calls = 0

    def get_outputs(self, camera):
        return {'rgb': self.pred, 'background': torch.zeros(3)}

    def get_loss_dict(self, outputs, batch, metrics_dict=None):
        self.loss_calls += 1
        return {'photo': outputs['rgb'].sum()}

    def composite_with_background(self, image, background): return image
    def get_gt_img(self, image): return image
    def _downscale_if_required(self, mask): return mask


class TrainingHookTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        path = Path(tmp.name) / 'image_1.npz'
        aligned = np.arange(20, dtype='float32').reshape(4,5) / 19
        np.savez_compressed(path, aligned=aligned, shifted=np.roll(aligned, 1, 0))
        self.b = TrainMapBinding(['image_1'], {'image_1': {'path': str(path),
                        'sha256': hashlib.sha256(path.read_bytes()).hexdigest()}},
                        {'image_1': [1,2]},
                        spatial_policy='full_frame_resize_bilinear_align_corners_false')
        self.m = Model()
        self.camera = types.SimpleNamespace(metadata={'cam_idx': 0})
        self.gt = torch.linspace(0, 1, 20).reshape(4,5,1).repeat(1,1,3)
        self.mask = torch.ones((4,5,1)); self.mask[0,0] = 0
        self.batch = {'image_idx': 0, 'image': self.gt, 'mask': self.mask}

    def install(self, **overrides):
        args = dict(condition='aligned', priority_fn=priority_fn,
                    geometry_guard=lambda *_: True, strategy_guard=lambda *_: True)
        args.update(overrides)
        return install_map_training(self.m, self.b, **args)

    def test_actual_priority_mask_and_current_rgb(self):
        state, uninstall = self.install()
        out = self.m.get_outputs(self.camera)
        losses = self.m.get_loss_dict(out, self.batch)
        actual = self.m.info['saliency_map'].clone()
        attention = self.b.get_map(camera_index=0, batch_index=0, model_stem='image_1',
                                   render_hw=(4,5), condition='aligned', device='cpu')
        expected, _ = priority_fn(attention, self.m.pred * self.mask, self.gt * self.mask,
                                  mode='attention_error', patch_grid=(37,37))
        self.assertTrue(torch.equal(actual, expected))
        self.assertFalse(actual.requires_grad)
        self.assertTrue(losses['photo'].requires_grad)
        self.assertEqual(state['priority_steps'], 1)
        self.m.pred = self.gt.flip(1).detach().requires_grad_()
        out2 = self.m.get_outputs(self.camera)
        self.m.get_loss_dict(out2, self.batch)
        self.assertFalse(torch.equal(actual, self.m.info['saliency_map']))
        self.assertEqual(state['priority_steps'], 2)
        uninstall()
        self.assertFalse(self.m._b3_map_binding_installed)

    def test_camera_and_batch_mismatch_fail_before_loss(self):
        self.install()
        out = self.m.get_outputs(self.camera)
        with self.assertRaises(ValueError):
            self.m.get_loss_dict(out, dict(self.batch, image_idx=1))
        self.assertEqual(self.m.loss_calls, 0)
        with self.assertRaises(RuntimeError): self.m.get_loss_dict(out, self.batch)

    def test_geometry_strategy_and_stale_render_fail(self):
        state, uninstall = self.install(geometry_guard=lambda *_: False)
        out = self.m.get_outputs(self.camera)
        with self.assertRaises(RuntimeError): self.m.get_loss_dict(out, self.batch)
        self.assertEqual(self.m.loss_calls, 0)
        uninstall()
        with self.assertRaises(RuntimeError): self.install(strategy_guard=lambda *_: False)
        self.install()
        with self.assertRaises(RuntimeError): self.m.get_loss_dict({'rgb': self.m.pred}, self.batch)

    def test_shifted_map_priority_differs_for_asymmetric_error(self):
        _, uninstall = self.install()
        out = self.m.get_outputs(self.camera); self.m.get_loss_dict(out, self.batch)
        aligned_priority = self.m.info['saliency_map'].clone()
        uninstall()
        self.install(condition='shifted')
        out = self.m.get_outputs(self.camera); self.m.get_loss_dict(out, self.batch)
        self.assertFalse(torch.equal(aligned_priority, self.m.info['saliency_map']))


if __name__ == '__main__': unittest.main()
