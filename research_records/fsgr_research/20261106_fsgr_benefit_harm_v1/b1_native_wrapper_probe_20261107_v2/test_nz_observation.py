"""Synthetic CPU restore/step using real Nerfstudio Trainer and callbacks.

Model, data, optimizer, checkpoint and rasterizer are synthetic; no GPU,
Trainer.setup, pretrained teacher or scientific run is performed.
"""
from collections import defaultdict
from contextlib import nullcontext
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import tempfile
import threading
from types import SimpleNamespace
import unittest
import torch
from gsplat.strategy.default import DefaultStrategy
from nerfstudio.engine.callbacks import TrainingCallback, TrainingCallbackLocation as L
from nerfstudio.engine.trainer import Trainer
import durable
from paired_nz import compare
from probe_nz import observe_native_step, restore_and_observe_first
from resource_guard import guarded_callbacks
from native_step import run_one


def digest(value):
    h = hashlib.sha256()
    def add(v):
        if isinstance(v, torch.Tensor):
            t = v.detach().cpu().contiguous(); h.update((str(t.dtype)+repr(tuple(t.shape))).encode()); h.update(t.numpy().tobytes())
        elif isinstance(v, dict):
            for key in sorted(v): h.update(str(key).encode()); add(v[key])
        elif isinstance(v, Camera): h.update(b'camera0')
        else: h.update(repr(v).encode())
    add(value); return h.hexdigest()


class Raster(torch.autograd.Function):
    @staticmethod
    def forward(ctx, projected): ctx.save_for_backward(projected); return projected.clone()
    @staticmethod
    def backward(ctx, gradient):
        projected, = ctx.saved_tensors; projected.absgrad = gradient.abs().clone(); return gradient


class Camera: metadata = {'cam_idx': 0}


class SyntheticNative:
    def __init__(self):
        self.param = torch.nn.Parameter(torch.zeros(2, 2, 2)); self.gauss_params = {'means': self.param}
        self.strategy = DefaultStrategy(absgrad=True, key_for_gradient='means2d')
        self.strategy_state = {'grad2d': torch.zeros(2), 'count': torch.zeros(2), 'scene_scale': 1.}
        self.optimizers = {}; self.step = 1000; self.training = True
        self.config = SimpleNamespace()
    def named_parameters(self): return [('means', self.param)]
    def get_outputs(self, camera):
        p = self.param*1; p.retain_grad()
        self.info = {'means2d': p, 'radii': torch.ones(2, 2), 'width': 2, 'height': 2,
                     'n_cameras': 2, 'gaussian_ids': torch.arange(2)}
        x = Raster.apply(p)
        return {'rgb': torch.cat((x, x[..., :1]), dim=-1)}
    def get_loss_dict(self, outputs, batch, metrics_dict=None):
        return {'main_loss': ((outputs['rgb'] - batch['image'])**2).mean()}
    def step_post_backward(self, step):
        self.strategy.step_post_backward(params=self.gauss_params, optimizers=self.optimizers,
            state=self.strategy_state, step=step, info=self.info, packed=False)


class SyntheticWrapper(SyntheticNative):
    def __init__(self):
        super().__init__(); self._vggt = None; self._using_feature_strategy = False
        self.config = SimpleNamespace(enable_perceptual_loss=False, beta=0., saliency_weighted_l1=False, max_gaussians=0)


class Pipeline:
    def __init__(self, model):
        self.model = model; self.cursor = 0
        self.datamanager = SimpleNamespace(train_dataset=SimpleNamespace(image_filenames=['/synthetic/a.png']))
    def train(self): self.model.training = True
    def get_train_loss_dict(self, step):
        self.cursor += 1; outputs = self.model.get_outputs(Camera())
        losses = self.model.get_loss_dict(outputs, {'image': torch.ones(2, 2, 3)})
        return outputs, losses, {}


class Optimizers:
    def __init__(self, model): self.model = model; self.parameters = {'means': [model.param]}; self.steps = 0
    def zero_grad_some(self, groups): self.model.param.grad = None
    def optimizer_scaler_step_some(self, scaler, groups): self.steps += 1
    def scheduler_step_all(self, step): pass


class Scaler:
    def get_scale(self): return 1.
    def scale(self, x): return x
    def update(self): pass


def component_digests(trainer):
    return {'parameter': digest(trainer.pipeline.model.param), 'optimizer': digest(trainer.optimizers.steps),
            'camera_cursor': digest(trainer.pipeline.cursor), 'rng': digest(torch.get_rng_state())}


def fixture(arm):
    model = SyntheticNative() if arm == 'N' else SyntheticWrapper()
    trainer = Trainer.__new__(Trainer); trainer.pipeline = Pipeline(model); trainer.optimizers = Optimizers(model)
    trainer.gradient_accumulation_steps = defaultdict(lambda: 1); trainer.grad_scaler = Scaler()
    trainer.device = 'cpu'; trainer.mixed_precision = False; trainer.config = SimpleNamespace(log_gradients=False)
    trainer.train_lock = threading.RLock(); trainer.step = 1000
    def before(step): model.step = step
    trainer.callbacks = [TrainingCallback([L.BEFORE_TRAIN_ITERATION], before),
                         TrainingCallback([L.AFTER_TRAIN_ITERATION], model.step_post_backward)]
    return trainer


def run_arm(arm):
    torch.manual_seed(1234); trainer = fixture(arm)
    root = Path(__file__).resolve().parents[2]/'20261106_understanding_allocation_v1/u1/source_worker/u2_integrated_guard_v18'
    module_path = root/'real_prefix_restore.py'
    if hashlib.sha256(module_path.read_bytes()).hexdigest() != '8f6e603761810b93470af4522e3a4a34509cca866a4ece991dddae12c3ff5db5':
        raise RuntimeError('historical verifier changed')
    module_spec = importlib.util.spec_from_file_location('_synthetic_nz_prefix', module_path)
    module = importlib.util.module_from_spec(module_spec); module_spec.loader.exec_module(module)
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td); (tmp/'checkpoint').write_bytes(b'checkpoint'); (tmp/'sidecar.pt').write_bytes(b'sidecar')
        initial_rng = torch.get_rng_state().clone()
        meta = {'checkpoint': str(tmp/'checkpoint'), 'checkpoint_sha256': hashlib.sha256(b'checkpoint').hexdigest(),
                'sidecar_sha256': hashlib.sha256(b'sidecar').hexdigest(), 'component_digests': component_digests(trainer),
                'first_forward': {'rgb': digest(torch.zeros(2, 2, 3)), 'camera': digest(Camera()), 'stem': 'a',
                                  'losses': digest({'main_loss': torch.tensor(1.)})}, 'step': 1000, 'next_step': 1001}
        (tmp/'paired_prefix.json').write_text(json.dumps(meta))
        def restore_sidecar(t, sidecar): t.pipeline.cursor = 0; t.optimizers.steps = 0; t.pipeline.model.step = 1000
        deps = SimpleNamespace(load_sidecar=lambda p: {'rng': initial_rng}, rebind=lambda t: ['means'],
            restore_sidecar=restore_sidecar, restore_rng=torch.set_rng_state, component_digests=component_digests,
            state_digest=digest, before_location=L.BEFORE_TRAIN_ITERATION, autocast=lambda t: nullcontext())
        verifier = module.make_real_prefix_verifier(tmp, deps, expected_meta_sha256=hashlib.sha256((tmp/'paired_prefix.json').read_bytes()).hexdigest())
        state = SimpleNamespace(state_digest=digest)
        restored, first_forward = restore_and_observe_first(trainer, verifier, state)
        first_state = component_digests(trainer)
        out = tmp/'out'; out.mkdir()
        with durable.resource_sinks(out) as (abort, event):
            with guarded_callbacks(trainer, task_id=f'B2_t02_s42_r0_{arm}_off_splatfacto_vggt', abort_sink=abort, event_sink=event):
                result, observed = run_one(trainer, step=1001, before=L.BEFORE_TRAIN_ITERATION,
                    after=L.AFTER_TRAIN_ITERATION, iteration=lambda t, step: Trainer.train_iteration(t, step),
                    observer=lambda: observe_native_step(trainer, 1001))
                losses = result[1]
                iteration_photo = {'value': float(losses['main_loss'].item()), 'sha256': digest(losses['main_loss'])}
                if trainer.step != 1001: raise RuntimeError('trainer step not advanced')
        if arm == 'Z' and trainer.pipeline.model._vggt is not None: raise RuntimeError('synthetic teacher unexpectedly loaded')
        receipt = {'arm': arm, 'status': 'OBSERVED_NEEDS_PAIRED_AUDIT', 'capture': 't02', 'seed': 42, 'repeat': 0,
                   'step': 1001, 'first_state': first_state, 'first_forward': first_forward,
                   'iteration_photo': iteration_photo, 'restored': restored}
        return {'receipt': receipt, 'tensors': {'applied_gradients': observed[0], 'adc_consumed': observed[1]}}


class ObservationTest(unittest.TestCase):
    def test_nz_first_forward_gradient_and_adc(self):
        if os.environ.get('CUDA_VISIBLE_DEVICES') != '' or torch.cuda.is_available():
            raise RuntimeError('CUDA-hidden CPU fixture required')
        rows = {arm: run_arm(arm) for arm in ('N', 'Z')}
        result = compare(rows, atol=0., rtol=0.)
        self.assertEqual(result['status'], 'PASS_NZ_COMPARISON')
        self.assertEqual(rows['N']['receipt']['first_forward']['photo']['value'], 1.)
        self.assertEqual(rows['Z']['receipt']['restored']['first_photo_loss_basis'], 'same-source whole native loss dictionary digest')
        rows['Z']['tensors']['adc_consumed']['absolute'] += 1
        self.assertEqual(compare(rows, atol=0., rtol=0.)['status'], 'FAIL_NZ_COMPARISON')

    def test_first_photo_digest_mismatch_refuses_and_restores_hooks(self):
        trainer = fixture('Z'); model = trainer.pipeline.model
        def bad_verifier(t):
            t.pipeline.get_train_loss_dict(1001)
            return {'photo_loss_sha256_new': 'wrong', 'first_photo_loss_basis': 'same-source whole native loss dictionary digest'}
        with self.assertRaisesRegex(RuntimeError, 'does not match verifier'):
            restore_and_observe_first(trainer, bad_verifier, SimpleNamespace(state_digest=digest))
        self.assertNotIn('get_outputs', vars(model)); self.assertNotIn('get_loss_dict', vars(model))
        self.assertIsNone(model._vggt)


if __name__ == '__main__': unittest.main()
