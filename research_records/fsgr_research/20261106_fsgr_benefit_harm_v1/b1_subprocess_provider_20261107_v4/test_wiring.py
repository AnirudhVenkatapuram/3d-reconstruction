"""CPU-only source-origin, signature and locked-default checks."""
import inspect
import json
import os
from pathlib import Path
import subprocess
import sys
import unittest
from unittest.mock import patch
import launch_authority
import probe
import provider
import release_gate
import source_guard
import launcher
import allocation
import watchdog


class WiringTest(unittest.TestCase):
    def pins(self):
        root = Path(__file__).resolve().parent
        return {str((root/(name+'.py')).resolve()): release_gate.sha256(root/(name+'.py'))
                for name in (*source_guard.MODULES, 'provider', 'legacy_config_worker')}

    def test_single_snapshot_sources_and_signatures(self):
        result = source_guard.verify({'source_and_input_sha256': self.pins()}, Path(__file__).parent/'provider.py')
        self.assertEqual(result['status'], 'SOURCE_WIRING_ONLY')
        self.assertEqual(result['module_count'], len(source_guard.MODULES))
        self.assertFalse(provider.PROVIDER_IMPLEMENTATION_READY)
        self.assertFalse(probe.PROBE_IMPLEMENTATION_READY)
        self.assertIsNone(launch_authority.MASTER_RELEASE_RECEIPT_SHA256)

    def test_changed_source_or_circular_authority_refused(self):
        pins = self.pins()
        pins[str((Path(__file__).parent/'control_scope.py').resolve())] = '0'*64
        with self.assertRaisesRegex(RuntimeError, 'source not frozen'):
            source_guard.verify({'source_and_input_sha256': pins}, Path(__file__).parent/'provider.py')
        pins = self.pins()
        pins[str(Path(launch_authority.__file__).resolve())] = '0'*64
        with self.assertRaisesRegex(RuntimeError, 'authority'):
            source_guard.verify({'source_and_input_sha256': pins}, Path(__file__).parent/'provider.py')

    def test_wrong_control_signature_refused(self):
        import control_scope
        with patch.object(control_scope, 'controlled_trainer', lambda trainer: None):
            with self.assertRaisesRegex(RuntimeError, 'control scope signature'):
                source_guard.verify({'source_and_input_sha256': self.pins()}, Path(__file__).parent/'provider.py')

    def test_child_cli_refuses_unreleased_before_loading_provider(self):
        root = Path(__file__).resolve().parent
        proc = subprocess.run([sys.executable, str(root/'child_entry.py'), '--receipt', 'missing',
            '--spec', 'missing', '--provider', 'missing', '--output', 'missing'],
            capture_output=True, text=True, timeout=20)
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn('NOT RELEASED', proc.stderr)

    def test_parent_origins_and_draft_source_manifest(self):
        root = Path(__file__).resolve().parent
        for module in (launcher, allocation, watchdog, launch_authority):
            self.assertEqual(Path(module.__file__).resolve().parent, root)
        draft = json.loads((root/'SOURCE_LOCK_DRAFT_v1.json').read_text())
        self.assertEqual(draft['status'], 'DRAFT_NOT_RELEASED')
        self.assertNotIn(str(Path(launch_authority.__file__).resolve()), draft['source_and_input_sha256'])
        for path, expected in draft['source_and_input_sha256'].items():
            self.assertEqual(release_gate.sha256(path), expected)

    def test_runtime_partition_requires_exact_frozen_value(self):
        env = {'SLURM_JOB_ID': '123', 'SLURM_JOB_ACCOUNT': 'ml_at_uva', 'SLURM_JOB_PARTITION': 'gpu-rivanna'}
        with patch.dict(os.environ, env), patch.object(probe.torch.cuda, 'is_available', return_value=True), \
             patch.object(probe.torch.cuda, 'device_count', return_value=1), \
             patch.object(probe.torch.cuda, 'get_device_name', return_value='NVIDIA RTX A6000'):
            probe._require_runtime({'partition_exact': 'gpu-rivanna'})
            with self.assertRaisesRegex(RuntimeError, 'GPU partition'):
                probe._require_runtime({'partition_exact': 'gpu'})


if __name__ == '__main__': unittest.main()
