"""Synthetic CPU integration of actual Trainer iteration + prefix verifier.

No trainer setup, real capture, pretrained teacher, checkpoint, CUDA, Slurm
or scientific fitting. This fixture cannot release or run the GPU probe.
"""
from collections import defaultdict
from contextlib import nullcontext
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parent
BASE = ROOT.parent
COMBINED = BASE / 'b1_combined_startup_20261107_v1'
LEGACY = BASE.parent / '20261106_understanding_allocation_v1/u1/source_worker/u2_integrated_guard_v18'


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _source_preflight():
    manifest = COMBINED / 'SHA256SUMS'
    if _sha(manifest) != '55fc701b3c983a337bbf43f7fb4437d391ed348026877ed18c083fe2cbf6c5c7':
        raise RuntimeError('combined snapshot manifest changed')
    for line in manifest.read_text().splitlines():
        expected, name = line.split('  ', 1)
        path = (COMBINED/name).resolve()
        if path.parent != COMBINED.resolve() or _sha(path) != expected:
            raise RuntimeError('combined snapshot changed: ' + name)
    if _sha(LEGACY/'real_prefix_restore.py') != '8f6e603761810b93470af4522e3a4a34509cca866a4ece991dddae12c3ff5db5':
        raise RuntimeError('legacy prefix verifier changed')


_source_preflight()
sys.path.insert(0, str(COMBINED))
sys.path.append(str(LEGACY))

import torch
from gsplat.strategy.default import DefaultStrategy
from nerfstudio.engine.callbacks import TrainingCallback, TrainingCallbackLocation as L
from nerfstudio.engine.trainer import Trainer
import nerfstudio.engine.trainer as trainer_module
if _sha(trainer_module.__file__) != 'dea32c3450b8e880a14a4c47f109abb8cd8a14e2e8e9875aca56abb68b0b2a99':
    raise RuntimeError('native trainer source changed')
from control_scope import controlled_trainer
import durable
from paired_audit import compare
from probe import _observe
from real_prefix_restore import make_real_prefix_verifier


def digest(value):
    h = hashlib.sha256()
    def add(v):
        if isinstance(v, torch.Tensor):
            t = v.detach().cpu().contiguous()
            h.update(('tensor:' + str(t.dtype) + ':' + repr(tuple(t.shape))).encode())
            h.update(t.numpy().tobytes())
        elif isinstance(v, dict):
            for key in sorted(v): h.update(str(key).encode()); add(v[key])
        elif isinstance(v, Camera):
            h.update(b'fixture-camera-0')
        else: h.update(repr(v).encode())
    add(value)
    return h.hexdigest()


def rng_state(): return torch.get_rng_state().clone()
def restore_rng(value): torch.set_rng_state(value)


class FakeRaster(torch.autograd.Function):
    @staticmethod
    def forward(ctx, projected):
        ctx.save_for_backward(projected)
        return projected.clone()
    @staticmethod
    def backward(ctx, gradient):
        projected, = ctx.saved_tensors
        projected.absgrad = gradient.abs().clone()
        return gradient


class Camera:
    metadata = {'cam_idx': 0}


class Model:
    def __init__(self):
        self.param = torch.nn.Parameter(torch.zeros(2, 2, 2))
        self.gauss_params = {'means': self.param}
        self.config = SimpleNamespace(enable_perceptual_loss=True, beta=1e-5, saliency_weighted_l1=False,
            max_gaussians=0, perceptual_target_source='matched_gt', perceptual_token_layer=-1,
            perceptual_render_size=518, perceptual_every_n_steps=1,
            vggt_checkpoint='synthetic-teacher', feature_cache_dir='synthetic-cache')
        self.strategy = DefaultStrategy(absgrad=True, key_for_gradient='means2d')
        self.strategy_state = {'grad2d': torch.zeros(2), 'count': torch.zeros(2), 'scene_scale': 1.}
        self.optimizers = {}
        self._using_feature_strategy = False
        self.training = True
        self.step = 1000
        self._vggt = None
        self._last_stem = 'a'
        self._last_guide = SimpleNamespace(tokens=torch.ones(1))
    def named_parameters(self): return [('means', self.param)]
    def _maybe_load_vggt(self):
        if self._vggt is None:
            self._vggt = torch.nn.Linear(3, 3)
            self._vggt.requires_grad_(False); self._vggt.eval()
        return self._vggt
    def _render_perceptual_tokens(self, image): return self._maybe_load_vggt()(image)
    def get_gt_img(self, image): return image
    def composite_with_background(self, image, background): return image
    def get_outputs(self, camera):
        projected = self.param * 1
        projected.retain_grad()
        self.info = {'means2d': projected, 'radii': torch.ones(2, 2), 'width': 2, 'height': 2,
                     'n_cameras': 2, 'gaussian_ids': torch.arange(2)}
        raw = FakeRaster.apply(projected)
        return {'rgb': torch.cat((raw, raw[..., :1]), dim=-1), 'background': torch.zeros(3)}
    def get_loss_dict(self, outputs, batch, metrics_dict=None):
        result = {'main_loss': ((outputs['rgb'] - batch['image']) ** 2).mean()}
        if self.config.enable_perceptual_loss:
            with torch.no_grad(): target = self._render_perceptual_tokens(batch['image'].detach())
            pred = self._render_perceptual_tokens(outputs['rgb'])
            result['perceptual_vggt'] = self.config.beta * ((pred - target) ** 2).mean()
        return result
    def step_post_backward(self, step):
        self.strategy.step_post_backward(params=self.gauss_params, optimizers=self.optimizers,
            state=self.strategy_state, step=step, info=self.info, packed=False)


class Pipeline:
    def __init__(self, model):
        self.model = model
        self.datamanager = SimpleNamespace(train_dataset=SimpleNamespace(image_filenames=['/synthetic/a.png']))
        self.cursor = 0
    def train(self): self.model.training = True
    def get_train_loss_dict(self, step):
        self.cursor += 1
        outputs = self.model.get_outputs(Camera())
        batch = {'image': torch.ones(2, 2, 3), 'image_idx': 0}
        losses = self.model.get_loss_dict(outputs, batch)
        return outputs, losses, {}


class Optimizers:
    def __init__(self, model):
        self.model = model; self.parameters = {'means': [model.param]}; self.steps = 0
    def zero_grad_some(self, groups): self.model.param.grad = None
    def optimizer_scaler_step_some(self, scaler, groups): self.steps += 1
    def scheduler_step_all(self, step): pass


class Scaler:
    def get_scale(self): return 1.0
    def scale(self, value): return value
    def update(self): pass


def component_digests(trainer):
    return {'fixture_parameter': digest(trainer.pipeline.model.param),
            'fixture_optimizer_steps': digest(trainer.optimizers.steps),
            'fixture_camera_cursor': digest(trainer.pipeline.cursor),
            'fixture_rng': digest(rng_state())}


def make_fixture():
    model = Model()
    trainer = Trainer.__new__(Trainer)
    trainer.pipeline = Pipeline(model)
    trainer.optimizers = Optimizers(model)
    trainer.gradient_accumulation_steps = defaultdict(lambda: 1)
    trainer.grad_scaler = Scaler()
    trainer.device = 'cpu'; trainer.mixed_precision = False
    trainer.config = SimpleNamespace(log_gradients=False)
    def before(step): model.step = step
    trainer.callbacks = [TrainingCallback([L.BEFORE_TRAIN_ITERATION], before),
                         TrainingCallback([L.AFTER_TRAIN_ITERATION], model.step_post_backward)]
    return trainer


def fixture_prefix(path, trainer):
    path = Path(path); (path/'checkpoint').write_bytes(b'synthetic-checkpoint')
    (path/'sidecar.pt').write_bytes(b'synthetic-sidecar')
    initial_rng = rng_state()
    meta = {'checkpoint': str(path/'checkpoint'), 'checkpoint_sha256': hashlib.sha256(b'synthetic-checkpoint').hexdigest(),
            'sidecar_sha256': hashlib.sha256(b'synthetic-sidecar').hexdigest(),
            'component_digests': component_digests(trainer),
            'first_forward': {'rgb': digest(torch.zeros(2, 2, 3)), 'camera': digest(Camera()), 'stem': 'a',
                              'losses': digest({'main_loss': torch.tensor(1.)})},
            'step': 1000, 'next_step': 1001}
    (path/'paired_prefix.json').write_text(json.dumps(meta))
    def restore_sidecar(t, sidecar):
        t.pipeline.cursor = 0; t.optimizers.steps = 0; t.pipeline.model.step = 1000
    deps = SimpleNamespace(load_sidecar=lambda p: {'rng': initial_rng}, rebind=lambda t: ['means'],
        restore_sidecar=restore_sidecar, restore_rng=restore_rng, component_digests=component_digests,
        state_digest=digest, before_location=L.BEFORE_TRAIN_ITERATION, autocast=lambda t: nullcontext())
    verifier = make_real_prefix_verifier(path, deps,
        expected_meta_sha256=hashlib.sha256((path/'paired_prefix.json').read_bytes()).hexdigest())
    return verifier


def run_arm(arm, *, tamper_sidecar=False):
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '' or torch.cuda.is_available():
        raise RuntimeError('explicit CUDA-hidden CPU fixture required')
    if arm not in ('C00', 'C10', 'C01', 'C11'): raise ValueError('unsupported fixture arm')
    torch.manual_seed(1234)
    trainer = make_fixture(); model = trainer.pipeline.model
    with tempfile.TemporaryDirectory() as tmp:
        verifier = fixture_prefix(tmp, trainer)
        if tamper_sidecar: (Path(tmp)/'sidecar.pt').write_bytes(b'corrupt')
        restored = verifier(trainer)
        first = component_digests(trainer)
        sources = {'train_stems': ['a'], 'teacher_checkpoint': 'synthetic-teacher', 'feature_cache_dir': 'synthetic-cache'}
        out = Path(tmp)/'output'; out.mkdir()
        with durable.resource_sinks(out) as (abort, event):
            with controlled_trainer(trainer, arm, sources, task_id=f'B2_t02_s42_r0_{arm}_off_splatfacto_vggt',
                    abort_sink=abort, event_sink=event, rng_state=rng_state, restore_rng=restore_rng,
                    state_digest=digest, restored_receipt=restored, expected_model_class=Model,
                    after_location=L.AFTER_TRAIN_ITERATION, atol=0., rtol=0.):
                for cb in trainer.callbacks: cb.run_callback_at_location(1001, location=L.BEFORE_TRAIN_ITERATION)
                primitive = SimpleNamespace(component_digests=component_digests, state_digest=digest)
                with _observe(trainer, primitive, 1001) as observation:
                    Trainer.train_iteration(trainer, 1001)
                    for cb in trainer.callbacks: cb.run_callback_at_location(1001, location=L.AFTER_TRAIN_ITERATION)
        receipt = {'status': 'OBSERVED_NEEDS_PAIRED_AUDIT', 'capture': 't02', 'seed': 42,
                   'step': 1001, 'arm': arm, 'first_state': first}
        tensors = {'captures': observation[0], 'applied_gradients': observation[1], 'adc_consumed': observation[2]}
        events = [json.loads(line) for line in (out/'resource_events.jsonl').read_text().splitlines()]
        return {'receipt': receipt, 'tensors': tensors, 'events': events, 'restored': restored,
                'trainer_steps': trainer.optimizers.steps, 'fixture_only': True}


def run_comparison():
    rows = {arm: run_arm(arm) for arm in ('C00', 'C10', 'C01', 'C11')}
    result = compare(rows, atol=0., rtol=0.)
    if result['status'] != 'PASS_COMPARISON': raise RuntimeError('synthetic four-arm comparison failed')
    return {'status': 'PASS_SYNTHETIC_CPU_ONLY', 'paired_checks': len(result['checks']),
            'arms': sorted(rows), 'actual_trainer_setup': False, 'gpu': False,
            'scientific_result': False, 'legacy_real_prefix_verifier_with_fake_inputs': True}


if __name__ == '__main__': print(json.dumps(run_comparison(), sort_keys=True))
