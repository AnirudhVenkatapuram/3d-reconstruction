"""Real config construction only; no Trainer.setup, teacher or GPU."""
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
import legacy_bridge as bridge
import resource_guard


def source_spec(root, arm):
    plan_path = Path('/scratch/qzf7nj/wriva/fsgr_research/20261101_t02_paired_growth_attribution_v1/PLAN.json').resolve(strict=True)
    source_root = (plan_path.parent/'source').resolve(strict=True)
    plan = json.loads(plan_path.read_text())
    pins = {str(plan_path): bridge.sha(plan_path), str((bridge.LEGACY/'SOURCE_PIN.json').resolve()): bridge.sha(bridge.LEGACY/'SOURCE_PIN.json'),
            str((bridge.ROOT/'legacy_config_worker.py').resolve()): bridge.sha(bridge.ROOT/'legacy_config_worker.py')}
    for name in plan['source_sha256']:
        path = (source_root/name).resolve(strict=True); pins[str(path)] = bridge.sha(path)
    return {'capture': 't02', 'seed': 42, 'arm': arm, 'source_and_input_sha256': pins,
        'python_executable': sys.executable, 'python_executable_sha256': bridge.sha(sys.executable),
        'legacy_constructor_timeout_seconds': 120, 'output_dir': str(root),
        'legacy_constructor_output_dir': str(root/'legacy_worker'), 'historical_source_root': str(source_root)}


class ConstructorTest(unittest.TestCase):
    def test_actual_native_and_wrapper_targets(self):
        for arm in ('N', 'Z'):
            with self.subTest(arm=arm), tempfile.TemporaryDirectory() as td:
                spec = source_spec(Path(td), arm)
                previous_guard = resource_guard
                with patch.dict(os.environ, {'CUDA_VISIBLE_DEVICES': ''}):
                    config, receipt = bridge.construct_in_subprocess(spec)
                from nerfstudio.models.splatfacto import SplatfactoModel
                from fsgr.model import FsgrModel
                self.assertIs(config.pipeline.model._target, SplatfactoModel if arm == 'N' else FsgrModel)
                self.assertEqual(receipt['arm'], arm)
                self.assertFalse(receipt['trainer_setup']); self.assertFalse(receipt['gpu_used'])
                self.assertIs(sys.modules['resource_guard'], previous_guard)
                if arm == 'Z':
                    model = config.pipeline.model
                    self.assertFalse(model.enable_perceptual_loss); self.assertEqual(model.beta, 0.)
                    self.assertIsNone(model.feature_cache_dir)


if __name__ == '__main__': unittest.main()
