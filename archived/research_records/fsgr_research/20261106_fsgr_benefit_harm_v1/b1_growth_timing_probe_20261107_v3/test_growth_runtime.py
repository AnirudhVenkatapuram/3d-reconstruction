"""CPU fake-only schedule, accounting and failure-rule checks."""
from contextlib import nullcontext
import json
from pathlib import Path
import tempfile
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import torch
import allocation
import durable
import growth_runtime as g
import launch_authority
import release_gate


class Strategy:
    refine_start_iter = 500; refine_stop_iter = 15000; refine_every = 100
    reset_every = 3000; pause_refine_after_reset = 355
    def __init__(self, model): self.model = model; self.selected = (0, 0)
    def _grow_gs(self, params, optimizers, state, step):
        n = len(self.model.gauss_params['means']) + sum(self.selected)
        self.model.gauss_params['means'] = torch.zeros(n, 3)
        return self.selected


class Model:
    def __init__(self):
        self.gauss_params = {'means': torch.zeros(2, 3)}
        self.strategy = Strategy(self)
        self.step = 1000
    def _render_perceptual_tokens(self, image): return image


class Callback:
    def __init__(self, model): self.model = model
    def run_callback_at_location(self, step, location):
        if location == 'before': self.model.step = step
        if location == 'after' and step == 1100:
            self.model.strategy._grow_gs(self.model.gauss_params, {}, {}, step)


def fixture():
    model = Model()
    pipeline = SimpleNamespace(model=model, train=lambda: None)
    trainer = SimpleNamespace(pipeline=pipeline, callbacks=[Callback(model)], train_lock=threading.RLock(), step=1000)
    def iteration(current, step):
        if current.step != step or model.step != step: raise RuntimeError('trainer/model step order differs')
        with torch.no_grad(): model._render_perceptual_tokens(torch.ones(1))
        with torch.enable_grad(): model._render_perceptual_tokens(torch.ones(1, requires_grad=True))
    return trainer, iteration


class Tests(unittest.TestCase):
    def test_schedule_requires_single_prescribed_event(self):
        trainer, _ = fixture(); strategy = trainer.pipeline.model.strategy
        self.assertEqual(g.validate_schedule(strategy)['pause_refine_after_reset'], 355)
        strategy.refine_every = 50
        with self.assertRaisesRegex(RuntimeError, 'exactly the prescribed'): g.validate_schedule(strategy)
        strategy.refine_every = 100; strategy.pause_refine_after_reset = 1200
        with self.assertRaisesRegex(RuntimeError, 'exactly the prescribed'): g.validate_schedule(strategy)

    def test_zero_selected_is_reported_not_retried(self):
        trainer, iteration = fixture(); events = []
        result = g.run_loop(trainer, before_location='before', after_location='after',
            run_iteration=iteration, synchronize=lambda: None, first_observer=lambda: nullcontext('first'), event_sink=events.append)
        self.assertEqual(len(events), 100); self.assertEqual(result['first_observations'], 'first')
        self.assertEqual(result['feature_training_steps_completed'], 100)
        self.assertEqual(result['teacher_forward_counts'], {'training_target': 100, 'rendered_prediction': 100})
        self.assertEqual(len(result['growth']), 1); self.assertFalse(result['growth'][0]['selected_any'])
        self.assertEqual(events[-1]['step'], 1100)
        self.assertTrue(all('quality' not in row and 'loss' not in row for row in events))

    def test_selected_growth_and_wrong_growth_semantics(self):
        trainer, iteration = fixture(); trainer.pipeline.model.strategy.selected = (1, 1)
        result = g.run_loop(trainer, before_location='before', after_location='after', run_iteration=iteration,
            synchronize=lambda: None, first_observer=lambda: nullcontext(None), event_sink=lambda _: None)
        self.assertEqual(result['growth'][0]['before'], 2)
        self.assertEqual(result['growth'][0]['after_growth_before_pruning'], 4)
        trainer, _ = fixture(); strategy = trainer.pipeline.model.strategy
        strategy._grow_gs = lambda *args: (1, 1)
        with self.assertRaisesRegex(RuntimeError, 'population semantics'):
            with g.witness_growth(trainer.pipeline.model): strategy._grow_gs({}, {}, {}, 1100)

    def test_failure_keeps_prior_step_events_and_restores_hooks(self):
        trainer, iteration = fixture(); model = trainer.pipeline.model
        def failing(current, step):
            if step == 1003: raise RuntimeError('fixture failure')
            iteration(current, step)
        with tempfile.TemporaryDirectory() as td:
            with self.assertRaisesRegex(RuntimeError, 'fixture failure'):
                with durable.timing_sink(td) as sink:
                    g.run_loop(trainer, before_location='before', after_location='after', run_iteration=failing,
                        synchronize=lambda: None, first_observer=lambda: nullcontext(None), event_sink=sink)
            events = [json.loads(line) for line in (Path(td)/'timing_events.jsonl').read_text().splitlines()]
            self.assertEqual([x['step'] for x in events], [1001, 1002])
        self.assertNotIn('_grow_gs', vars(model.strategy)); self.assertNotIn('_render_perceptual_tokens', vars(model))

    def test_missing_feature_forward_fails_before_step_receipt(self):
        trainer, _ = fixture(); events = []
        def incomplete(current, step):
            with torch.enable_grad(): current.pipeline.model._render_perceptual_tokens(torch.ones(1, requires_grad=True))
        with self.assertRaisesRegex(RuntimeError, 'each step must run'):
            g.run_loop(trainer, before_location='before', after_location='after', run_iteration=incomplete,
                synchronize=lambda: None, first_observer=lambda: nullcontext(None), event_sink=events.append)
        self.assertEqual(events, [])

    def test_missing_before_callback_step_binding_refused(self):
        trainer, iteration = fixture(); trainer.callbacks = []
        with self.assertRaisesRegex(RuntimeError, 'before callbacks did not bind native model step'):
            g.run_loop(trainer, before_location='before', after_location='after', run_iteration=iteration,
                synchronize=lambda: None, first_observer=lambda: nullcontext(None), event_sink=lambda _: None)

    def test_same_four_gpu_hour_envelope_and_timing_gate(self):
        budget = {'phase': 'B2_CORRECTNESS', 'cap_gpu_seconds': 14400, 'charged_gpu_seconds': 3600,
                  'tasks': [{'task_id': 'timing', 'max_allocation_seconds': 10800}]}
        self.assertEqual(allocation.validate_budget(budget, 'timing'), 10800)
        budget['charged_gpu_seconds'] += 1
        with self.assertRaisesRegex(RuntimeError, 'budget exceeded'): allocation.validate_budget(budget, 'timing')
        with tempfile.TemporaryDirectory() as td:
            root = Path(td); source = root/'source'; source.write_text('fixture')
            spec = {'status': 'FROZEN_B2_CORRECTNESS', 'phase': 'B2_CORRECTNESS', 'probe_kind': 'GROWTH_TIMING',
                'start_step': 1001, 'end_step': 1100, 'growth_step': 1100, 'steps': 100,
                'quality_metrics_allowed': False, 'arm': 'C10', 'context': 'off', 'capture': 't02', 'seed': 42,
                'repeat': 0, 'task_id': 'B2C_TIMING_t02_s42_r0_C10_off_splatfacto_vggt',
                'max_gpu_seconds': 100, 'source_and_input_sha256': {str(source): release_gate.sha256(source)}}
            path = root/'spec.json'; path.write_text(json.dumps(spec))
            receipt = root/'receipt.json'; receipt.write_text(json.dumps({'decision': 'PASS_B1_RELEASE_B2_CORRECTNESS_ONLY', 'spec_sha256': release_gate.sha256(path)}))
            with patch.object(launch_authority, 'MASTER_RELEASE_RECEIPT_SHA256', release_gate.sha256(receipt)):
                self.assertEqual(release_gate.check(receipt, path)[0]['steps'], 100)
            spec['quality_metrics_allowed'] = True; path.write_text(json.dumps(spec))
            receipt.write_text(json.dumps({'decision': 'PASS_B1_RELEASE_B2_CORRECTNESS_ONLY', 'spec_sha256': release_gate.sha256(path)}))
            with patch.object(launch_authority, 'MASTER_RELEASE_RECEIPT_SHA256', release_gate.sha256(receipt)):
                with self.assertRaisesRegex(RuntimeError, 'never evaluates quality'): release_gate.check(receipt, path)


if __name__ == '__main__': unittest.main()
