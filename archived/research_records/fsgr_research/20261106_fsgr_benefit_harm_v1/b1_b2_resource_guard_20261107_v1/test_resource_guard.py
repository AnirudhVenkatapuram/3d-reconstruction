"""CPU tests using installed gsplat DefaultStrategy and Nerfstudio callbacks."""
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import sys
import unittest
import torch
from gsplat.strategy.default import DefaultStrategy
from nerfstudio.engine.callbacks import TrainingCallback, TrainingCallbackLocation as L
import resource_guard as g

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'b1_route_contract_v1'))
from route_adapter import CandidateRouteAdapter

TASK = 'B2_t02_s42_r0_C10_off_splatfacto_vggt'


class Model:
    def __init__(self):
        self.strategy = DefaultStrategy(absgrad=True, refine_start_iter=500, refine_stop_iter=15000,
            refine_every=100, reset_every=3000, pause_refine_after_reset=200,
            grow_grad2d=.1, grow_scale3d=.1, prune_opa=.01,
            prune_scale3d=100., refine_scale2d_stop_iter=0)
        self._using_feature_strategy = False
        self.config = SimpleNamespace(max_gaussians=0, enable_perceptual_loss=True, beta=1e-5)
        self.gauss_params = {
            'means': torch.nn.Parameter(torch.arange(9.).reshape(3, 3)),
            'scales': torch.nn.Parameter(torch.tensor([[-3., -3., -3.], [0., 0., 0.], [-3., -3., -3.]])),
            'opacities': torch.nn.Parameter(torch.tensor([[0.], [0.], [-10.]])),
            'quats': torch.nn.Parameter(torch.tensor([[1., 0., 0., 0.]] * 3)),
        }
        self.optimizers = {k: torch.optim.Adam([v], lr=.001) for k, v in self.gauss_params.items()}
        self.strategy_state = {'grad2d': torch.zeros(3), 'count': torch.zeros(3), 'scene_scale': 1.}
        projected = torch.zeros(1, 3, 2, requires_grad=True)
        projected.absgrad = torch.ones(1, 3, 2)
        self.info = {'width': 2, 'height': 2, 'n_cameras': 1, 'radii': torch.ones(1, 3),
                     'gaussian_ids': torch.arange(3), 'means2d': projected}
        self.step = 0
    def get_loss_dict(self, *args, **kwargs): return {}
    def step_post_backward(self, step):
        self.strategy.step_post_backward(self.gauss_params, self.optimizers, self.strategy_state,
                                         step, self.info, packed=False)


def setup():
    model = Model()
    def before(step): model.step = step
    trainer = SimpleNamespace(pipeline=SimpleNamespace(model=model),
        callbacks=[TrainingCallback([L.BEFORE_TRAIN_ITERATION], before),
                   TrainingCallback([L.AFTER_TRAIN_ITERATION], model.step_post_backward)],
        optimizers=SimpleNamespace(parameters={'means': object()}),
        gradient_accumulation_steps=defaultdict(lambda: 1),
        grad_scaler=SimpleNamespace(get_scale=lambda: 1.))
    return trainer


def run_callbacks(trainer, step=1100):
    for location in (L.BEFORE_TRAIN_ITERATION, L.AFTER_TRAIN_ITERATION):
        for callback in trainer.callbacks:
            callback.run_callback_at_location(step, location=location)


class GuardTest(unittest.TestCase):
    def test_real_refinement_duplicate_split_prune_and_order(self):
        trainer, events, aborts = setup(), [], []
        with patch.object(g, 'LIMIT', 100):
            with g.guarded_callbacks(trainer, task_id=TASK, abort_sink=aborts.append, event_sink=events.append):
                run_callbacks(trainer)
        self.assertEqual(aborts, [])
        boundaries = [x['operation'] for x in events if x['status'] == 'BOUNDARY']
        self.assertEqual(boundaries, ['before_iteration', 'before_adc', 'after_adc'])
        ops = [(x['operation'], x['before'], x['selected'], x['projected']) for x in events if x['status'] == 'BEFORE_OPERATION']
        self.assertEqual(ops, [('duplicate', 3, 2, 5), ('split', 5, 1, 6), ('remove', 6, 2, 4)])
        self.assertEqual(len(trainer.pipeline.model.gauss_params['means']), 4)
        self.assertEqual(len(trainer.callbacks), 2)

    def test_abort_prevents_first_topology_mutation(self):
        trainer, events, aborts = setup(), [], []
        with patch.object(g, 'LIMIT', 3):
            with self.assertRaises(g.ResourceAbort):
                with g.guarded_callbacks(trainer, task_id=TASK, abort_sink=aborts.append, event_sink=events.append):
                    run_callbacks(trainer)
        self.assertEqual(len(trainer.pipeline.model.gauss_params['means']), 3)
        self.assertEqual((aborts[0]['operation'], aborts[0]['projected']), ('duplicate', 5))
        self.assertFalse(aborts[0]['algorithmic_count_cap'])
        self.assertEqual(len(trainer.callbacks), 2)

    def test_abort_split_after_successful_duplicate(self):
        trainer, aborts = setup(), []
        with patch.object(g, 'LIMIT', 5):
            with self.assertRaises(g.ResourceAbort):
                with g.guarded_callbacks(trainer, task_id=TASK, abort_sink=aborts.append, event_sink=lambda _: None):
                    run_callbacks(trainer)
        self.assertEqual(len(trainer.pipeline.model.gauss_params['means']), 5)
        self.assertEqual((aborts[0]['operation'], aborts[0]['before'], aborts[0]['projected']), ('split', 5, 6))

    def test_guard_and_route_adapter_install_in_order(self):
        trainer = setup()
        with g.guarded_callbacks(trainer, task_id=TASK, abort_sink=lambda _: None, event_sink=lambda _: None):
            adapter = CandidateRouteAdapter(trainer, 'C10', L.AFTER_TRAIN_ITERATION).install()
            adapter.uninstall()
        self.assertEqual(len(trainer.callbacks), 2)

    def test_feature_strategy_and_count_cap_refused(self):
        trainer = setup()
        trainer.pipeline.model._using_feature_strategy = True
        with self.assertRaisesRegex(RuntimeError, 'feature strategy'):
            with g.guarded_callbacks(trainer, task_id=TASK, abort_sink=lambda _: None, event_sink=lambda _: None): pass
        trainer = setup()
        trainer.pipeline.model.config.max_gaussians = 1
        with self.assertRaisesRegex(RuntimeError, 'max_gaussians'):
            with g.guarded_callbacks(trainer, task_id=TASK, abort_sink=lambda _: None, event_sink=lambda _: None): pass

    def test_monkeypatched_strategy_method_refused(self):
        trainer = setup()
        with patch.object(DefaultStrategy, '_grow_gs', lambda *a, **k: None):
            with self.assertRaisesRegex(RuntimeError, 'class strategy override'):
                with g.guarded_callbacks(trainer, task_id=TASK, abort_sink=lambda _: None, event_sink=lambda _: None): pass


if __name__ == '__main__': unittest.main()
