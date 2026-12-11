"""CPU-only source/signature/default-deny checks."""
from pathlib import Path
import json
import unittest
import launch_authority
import probe
import provider
import release_gate
import resource_guard
import source_guard


class WiringTest(unittest.TestCase):
    def pins(self):
        root = Path(__file__).resolve().parent
        return {str((root/(name+'.py')).resolve()): release_gate.sha256(root/(name+'.py'))
                for name in (*source_guard.MODULES, 'provider', 'legacy_config_worker')}
    def test_source_wiring_and_default_blocks(self):
        root = Path(__file__).resolve().parent
        self.assertEqual(source_guard.verify({'source_and_input_sha256': self.pins()}, root/'provider.py')['status'], 'SOURCE_WIRING_ONLY')
        self.assertFalse(probe.PROBE_IMPLEMENTATION_READY); self.assertFalse(provider.PROVIDER_IMPLEMENTATION_READY)
        self.assertIsNone(launch_authority.MASTER_RELEASE_RECEIPT_SHA256)
        with self.assertRaisesRegex(RuntimeError, 'NOT RELEASED'):
            probe.run_growth_timing(receipt_path='missing', spec_path='missing', provider_path='missing', output_dir='missing')
    def test_task_identity_is_separate_from_scientific_row(self):
        timing = 'B2C_TIMING_t02_s42_r0_C10_off_splatfacto_vggt'
        science = 'B2_t02_s42_r0_C10_off_splatfacto_vggt'
        self.assertIsNotNone(resource_guard.TASK.fullmatch(timing))
        self.assertIsNone(resource_guard.TASK.fullmatch(science))
    def test_changed_source_fails(self):
        root = Path(__file__).resolve().parent; pins = self.pins()
        pins[str((root/'growth_runtime.py').resolve())] = '0'*64
        with self.assertRaisesRegex(RuntimeError, 'source not frozen'):
            source_guard.verify({'source_and_input_sha256': pins}, root/'provider.py')
    def test_latest_source_draft_matches(self):
        root = Path(__file__).resolve().parent
        draft = json.loads((root/'SOURCE_LOCK_DRAFT_v4.json').read_text())
        self.assertEqual(draft['status'], 'DRAFT_NOT_RELEASED')
        for path, expected in draft['source_and_input_sha256'].items():
            self.assertEqual(release_gate.sha256(path), expected)


if __name__ == '__main__': unittest.main()
