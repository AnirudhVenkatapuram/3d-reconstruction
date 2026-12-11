"""Exercise current source-pinned B3 config entry across all draft rows.

Fabricated config/Trainer only: there is no Trainer setup, real data or GPU.
"""
import importlib.util
import json
import sys
import types
import unittest
from pathlib import Path
from unittest.mock import patch

import audit


class FakeTrainer:
    def __init__(self, *args, **kwargs): raise AssertionError('trainer construction forbidden')
    def setup(self, *args, **kwargs): raise AssertionError('trainer setup forbidden')


class FakeConfig:
    def __init__(self):
        self._target = FakeTrainer
        self.output_dir = Path('/unreleased/old')
        self.pipeline = types.SimpleNamespace(model=types.SimpleNamespace(densify_saliency_lambda=0,
                                                                         max_gaussians=0))


class SetupCandidateTest(unittest.TestCase):
    def setUp(self):
        self.previous_modules = set(sys.modules)
        source = audit.ROOT/'b1_b3_reconciled_provider_20261107_v2/provider.py'
        spec = importlib.util.spec_from_file_location('_b3_under_audit', source)
        self.provider = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = self.provider
        spec.loader.exec_module(self.provider)

    def tearDown(self):
        for name in set(sys.modules) - self.previous_modules:
            if name.startswith('_b3_reconciled_') or name == '_b3_under_audit':
                sys.modules.pop(name, None)

    def test_all_40_draft_routes_remain_blocked_and_copy_base_config(self):
        modules = self.provider.load_candidate_sources()
        rows = json.loads((audit.ROOT/'b1_b3_child_spec_draft_20261107_v1/B3_CHILD_SPEC_DRAFT.json').read_text())['rows']
        seen = set()
        fake_module = types.ModuleType('nerfstudio.engine.trainer'); fake_module.Trainer = FakeTrainer
        with patch.dict(sys.modules, {'nerfstudio.engine.trainer': fake_module}):
            for row in rows:
                with self.subTest(task=row['task_id']):
                    output = Path('/tmp/b3_cpu_fixture')/row['task_id']/'trainer'
                    base = FakeConfig()
                    candidate, receipt = self.provider.prepare_config(base, output, arm=row['arm'],
                        context=row['context'], provider=modules['provider_c'])
                    self.assertIsNot(candidate, base)
                    self.assertIs(base._target, FakeTrainer)
                    self.assertEqual(candidate.output_dir, output)
                    self.assertEqual(receipt['base_arm'], 'C11' if row['arm'] == 'CS' else row['arm'])
                    self.assertEqual(receipt['b3_arm'], row['arm'])
                    self.assertEqual(receipt['context'], row['context'])
                    self.assertEqual(receipt['after_restore_map_lambda'], 0.25)
                    self.assertIs(receipt['execution_authority'], False)
                    self.assertEqual(candidate.pipeline.model.max_gaussians, 0)
                    self.assertEqual(candidate.pipeline.model.densify_saliency_lambda, 0)
                    self.assertFalse(output.exists())
                    seen.add(row['task_id'])
        self.assertEqual(len(seen), 40)
        with self.assertRaisesRegex(RuntimeError, 'NOT RELEASED'):
            self.provider.open_runtime()


if __name__ == '__main__': unittest.main()
