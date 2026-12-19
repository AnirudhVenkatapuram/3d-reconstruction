"""CPU-only real legacy constructor with unified modules already imported."""
import json
import inspect
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
import legacy_bridge as bridge
import resource_guard
import teacher_data_guard


def source_spec(root):
    plan_path = Path('/scratch/qzf7nj/wriva/fsgr_research/20261101_t02_paired_growth_attribution_v1/PLAN.json').resolve(strict=True)
    source_root = (plan_path.parent/'source').resolve(strict=True)
    plan = json.loads(plan_path.read_text())
    pins = {str(plan_path): bridge.sha(plan_path),
            str((bridge.LEGACY/'SOURCE_PIN.json').resolve()): bridge.sha(bridge.LEGACY/'SOURCE_PIN.json'),
            str((bridge.ROOT/'legacy_config_worker.py').resolve()): bridge.sha(bridge.ROOT/'legacy_config_worker.py')}
    for name in plan['source_sha256']:
        path = (source_root/name).resolve(strict=True)
        pins[str(path)] = bridge.sha(path)
    for name in ('real_prefix_restore', 'pinned_initialization', 'audited_sources'):
        path = (bridge.LEGACY/(name+'.py')).resolve(strict=True)
        pins[str(path)] = bridge.sha(path)
    return {'capture': 't02', 'seed': 42, 'source_and_input_sha256': pins,
        'python_executable': sys.executable, 'python_executable_sha256': bridge.sha(sys.executable),
        'legacy_constructor_timeout_seconds': 120, 'output_dir': str(root),
        'legacy_constructor_output_dir': str(root/'legacy_worker'), 'historical_source_root': str(source_root)}


class BridgeTest(unittest.TestCase):
    def test_real_isolated_constructor_does_not_clobber_unified_modules(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td); spec = source_spec(root)
            old_guard, old_teacher = resource_guard, teacher_data_guard
            with patch.dict(os.environ, {'CUDA_VISIBLE_DEVICES': ''}):
                config, receipt = bridge.construct_in_subprocess(spec)
            self.assertIs(sys.modules['resource_guard'], old_guard)
            self.assertIs(sys.modules['teacher_data_guard'], old_teacher)
            self.assertEqual(receipt['status'], 'CPU_CONFIG_ONLY_NO_TRAINING')
            self.assertFalse(receipt['trainer_setup']); self.assertFalse(receipt['gpu_used'])
            self.assertTrue(config.pipeline.model.enable_perceptual_loss)
            self.assertEqual(config.pipeline.model.beta, 1e-5)
            self.assertTrue((root/'legacy_worker/SUBPROCESS_STDERR.txt').exists())
            from nerfstudio.engine.trainer import Trainer
            from nerfstudio.models.splatfacto import SplatfactoModel
            from fsgr.model import FsgrModel
            import fsgr.research.paired_state as state
            from fsgr.research.controls import rebind_loaded_optimizer_parameters
            for obj in (Trainer, SplatfactoModel, FsgrModel, state.component_digests, rebind_loaded_optimizer_parameters):
                source = str(Path(inspect.getsourcefile(obj)).resolve())
                spec['source_and_input_sha256'][source] = bridge.sha(source)
            deps = bridge.runtime_dependencies(spec)
            self.assertIs(deps.Trainer, Trainer)
            self.assertIs(deps.wrapper_class, FsgrModel)
            for name in ('real_prefix_restore', 'pinned_initialization', 'audited_sources'):
                module = bridge.legacy_module(name, spec)
                self.assertEqual(Path(module.__file__).resolve(), (bridge.LEGACY/(name+'.py')).resolve())
            self.assertIs(sys.modules['resource_guard'], old_guard)
            self.assertIs(sys.modules['teacher_data_guard'], old_teacher)

    def test_wrong_worker_source_pin_refused_before_subprocess(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td); spec = source_spec(root)
            spec['source_and_input_sha256'][str((bridge.ROOT/'legacy_config_worker.py').resolve())] = '0'*64
            with self.assertRaisesRegex(RuntimeError, 'mismatched pinned source'):
                bridge.construct_in_subprocess(spec)
            self.assertFalse((root/'legacy_worker').exists())


if __name__ == '__main__': unittest.main()
