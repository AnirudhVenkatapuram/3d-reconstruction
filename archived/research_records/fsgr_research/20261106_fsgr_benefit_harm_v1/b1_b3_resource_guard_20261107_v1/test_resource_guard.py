"""CPU tests using pinned feature strategy and Nerfstudio callbacks."""
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import hashlib
import tempfile
import types
import sys
import unittest
import torch
import numpy as np
from gsplat.strategy.default import DefaultStrategy
from nerfstudio.engine.callbacks import TrainingCallback, TrainingCallbackLocation as L
import resource_guard as g

sys.path.insert(0, '/scratch/qzf7nj/wriva/fsgr_research/20261101_t02_paired_growth_attribution_v1/source/python')
from fsgr.feature_steered_strategy import make_feature_steered_strategy
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'b1_route_contract_v1'))
from route_adapter import CandidateRouteAdapter
from check_synthetic import FakeRaster
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'b1_derived_guide_audit_20261107'))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'b1_map_training_candidate_20261107'))
from map_binding import TrainMapBinding
from map_training import install_map_training, install_map_adc_guard
from test_map_training import priority_fn

TASK = 'B3_t02_s42_r0_C10_aligned_splatfacto_vggt'


class Model:
    def __init__(self):
        self.strategy = make_feature_steered_strategy(saliency_lambda=.25, max_gaussians=0,
            absgrad=True, refine_start_iter=500, refine_stop_iter=15000,
            refine_every=100, reset_every=3000, pause_refine_after_reset=200,
            grow_grad2d=.1, grow_scale3d=.1, prune_opa=.01,
            prune_scale3d=100., refine_scale2d_stop_iter=0)
        self._using_feature_strategy = True
        self.config = SimpleNamespace(max_gaussians=0, enable_perceptual_loss=True, beta=1e-5)
        self.gauss_params = {
            'means': torch.nn.Parameter(torch.arange(9.).reshape(3, 3)),
            'scales': torch.nn.Parameter(torch.tensor([[-3., -3., -3.], [0., 0., 0.], [-3., -3., -3.]])),
            'opacities': torch.nn.Parameter(torch.tensor([[0.], [0.], [-10.]])),
            'quats': torch.nn.Parameter(torch.tensor([[1., 0., 0., 0.]] * 3)),
        }
        self.optimizers = {k: torch.optim.Adam([v], lr=.001) for k, v in self.gauss_params.items()}
        self.strategy_state = {'grad2d': torch.zeros(3), 'count': torch.zeros(3), 'scene_scale': 1.,
                               'saliency_sum': None, 'saliency_count': None}
        projected = torch.zeros(1, 3, 2, requires_grad=True)
        projected.absgrad = torch.ones(1, 3, 2)
        self.info = {'width': 2, 'height': 2, 'n_cameras': 1, 'radii': torch.ones(1, 3),
                     'gaussian_ids': torch.arange(3), 'means2d': projected,
                     'saliency_map': torch.ones(2,2)}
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

    def test_wrong_strategy_and_count_cap_refused(self):
        trainer = setup()
        trainer.pipeline.model.strategy = DefaultStrategy()
        with self.assertRaisesRegex(RuntimeError, 'FeatureSteeredStrategy'):
            with g.guarded_callbacks(trainer, task_id=TASK, abort_sink=lambda _: None, event_sink=lambda _: None): pass
        trainer = setup()
        trainer.pipeline.model.config.max_gaussians = 1
        with self.assertRaisesRegex(RuntimeError, 'max_gaussians'):
            with g.guarded_callbacks(trainer, task_id=TASK, abort_sink=lambda _: None, event_sink=lambda _: None): pass
        trainer = setup(); trainer.pipeline.model.strategy.saliency_lambda = .5
        with self.assertRaisesRegex(RuntimeError, 'coefficient'):
            with g.guarded_callbacks(trainer, task_id=TASK, abort_sink=lambda _: None, event_sink=lambda _: None): pass

    def test_wrong_phase_refused_and_failed_abort_persistence_stops(self):
        trainer = setup()
        with self.assertRaises(ValueError):
            with g.guarded_callbacks(trainer,task_id='B2_t02_s42_r0_C10_off_splatfacto_vggt',
                                     abort_sink=lambda _:None,event_sink=lambda _:None): pass
        def fail_sink(_): raise OSError('abort sink unavailable')
        with patch.object(g, 'LIMIT', 3):
            with self.assertRaisesRegex(OSError, 'abort sink unavailable'):
                with g.guarded_callbacks(trainer,task_id=TASK,abort_sink=fail_sink,event_sink=lambda _:None):
                    run_callbacks(trainer)
        self.assertEqual(len(trainer.pipeline.model.gauss_params['means']),3)

    def test_monkeypatched_strategy_method_refused(self):
        trainer = setup()
        with patch.object(type(trainer.pipeline.model.strategy), '_grow_gs', lambda *a, **k: None):
            with self.assertRaisesRegex(RuntimeError, 'class strategy override'):
                with g.guarded_callbacks(trainer, task_id=TASK, abort_sink=lambda _: None, event_sink=lambda _: None): pass

    def test_map_priority_route_and_real_feature_adc_composition(self):
        trainer, events, aborts = setup(), [], []
        model = trainer.pipeline.model
        model.training = True; model._last_stem = 'a'; model.step = 1100
        model.projected_params = torch.zeros((1,3,2), requires_grad=True)
        def outputs(m, camera):
            projected = m.projected_params * 1; projected.retain_grad()
            m.info['means2d'] = projected
            flat = FakeRaster.apply(projected).reshape(-1)
            return {'rgb':torch.cat([flat,flat]).reshape(2,2,3), 'background':torch.zeros(3)}
        def losses(m, output, batch, metrics_dict=None):
            rgb = output['rgb']
            return {'main_loss': ((rgb-batch['image'])**2).mean(),
                    'perceptual_vggt': (rgb*.2).sum()}
        model.get_outputs = types.MethodType(outputs, model)
        model.get_loss_dict = types.MethodType(losses, model)
        model.get_gt_img = lambda x:x
        model.composite_with_background = lambda x,b:x
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'a.npz'; aligned=np.array([[0.,.25],[.75,1.]],dtype=np.float32)
            np.savez_compressed(path, aligned=aligned, shifted=np.roll(aligned,1,0))
            binding=TrainMapBinding(['a'],{'a':{'path':str(path),'sha256':hashlib.sha256(path.read_bytes()).hexdigest()}},
                {'a':[1,1]},spatial_policy='full_frame_resize_bilinear_align_corners_false')
            state, unmap=install_map_training(model,binding,'aligned',priority_fn,
                geometry_guard=lambda *_:True,strategy_guard=lambda *_:True)
            camera=SimpleNamespace(metadata={'cam_idx':0})
            batch={'image_idx':0,'image':torch.tensor([[[.1,.2,.3],[.4,.5,.6]],[[.7,.8,.9],[.3,.5,.7]]])}
            with patch.object(g, 'LIMIT', 100):
                with g.guarded_callbacks(trainer,task_id=TASK,abort_sink=aborts.append,event_sink=events.append):
                    adapter=CandidateRouteAdapter(trainer,'C10',L.AFTER_TRAIN_ITERATION).install()
                    unguard=install_map_adc_guard(model,state,adapter)
                    for callback in trainer.callbacks:
                        callback.run_callback_at_location(1100,location=L.BEFORE_TRAIN_ITERATION)
                    output=model.get_outputs(camera); result=model.get_loss_dict(output,batch)
                    priority=model.info['saliency_map'].clone()
                    sum(result.values()).backward()
                    for callback in trainer.callbacks:
                        callback.run_callback_at_location(1100,location=L.AFTER_TRAIN_ITERATION)
                    self.assertTrue(torch.equal(model.info['saliency_map'],priority))
                    self.assertEqual(state['priority_steps'],1)
                    self.assertEqual([e['operation'] for e in events if e['status']=='BOUNDARY'],
                                     ['before_iteration','before_adc','after_adc'])
                    self.assertTrue(any(e['status']=='BEFORE_OPERATION' for e in events))
                    self.assertIsNone(state['ready']); self.assertIsNone(adapter.pending)
                    unguard(); adapter.uninstall()
            unmap()
        self.assertEqual(aborts,[])


if __name__ == '__main__': unittest.main()
