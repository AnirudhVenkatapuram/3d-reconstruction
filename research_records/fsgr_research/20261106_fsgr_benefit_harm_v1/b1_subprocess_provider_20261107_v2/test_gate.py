"""CPU-only tests for fail-closed release and source/input pins."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import release_gate
import probe


class GateTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        root = Path(self.tmp.name)
        self.source = root / 'source.py'
        self.source.write_text('locked\n')
        self.spec = root / 'spec.json'
        self.receipt = root / 'receipt.json'
        self.base = {'status': 'FROZEN_B2_CORRECTNESS', 'phase': 'B2_CORRECTNESS',
            'start_step': 1001, 'steps': 1, 'arm': 'C10', 'context': 'off',
            'capture': 't02', 'seed': 42, 'max_gpu_seconds': 30,
            'repeat': 0, 'task_id': 'B2_t02_s42_r0_C10_off_splatfacto_vggt',
            'source_and_input_sha256': {str(self.source): release_gate.sha256(self.source)}}
        self.write_spec()

    def tearDown(self): self.tmp.cleanup()

    def write_spec(self):
        self.spec.write_text(json.dumps(self.base))
        self.receipt.write_text(json.dumps({'decision': 'PASS_B1_RELEASE_B2_CORRECTNESS_ONLY',
                                            'spec_sha256': release_gate.sha256(self.spec)}))

    def test_unreleased_refuses_before_runtime(self):
        with self.assertRaisesRegex(RuntimeError, 'no master B1 approval'):
            probe.run_one_step(receipt_path=self.receipt, spec_path=self.spec,
                               provider_path=self.source, output_dir=self.spec.parent / 'unused')
        self.assertFalse((self.spec.parent / 'unused').exists())

    def test_pinned_fixture_and_tampering(self):
        with patch.object(release_gate.launch_authority, 'MASTER_RELEASE_RECEIPT_SHA256', release_gate.sha256(self.receipt)):
            spec, _ = release_gate.check(self.receipt, self.spec)
            self.assertEqual(spec['arm'], 'C10')
            self.source.write_text('changed\n')
            with self.assertRaisesRegex(RuntimeError, 'source/input hash mismatch'):
                release_gate.check(self.receipt, self.spec)

    def test_bad_scope_refused(self):
        for key, value in (('steps', 2), ('context', 'aligned'), ('max_gpu_seconds', 14401)):
            with self.subTest(key=key):
                old = self.base[key]
                self.base[key] = value
                self.write_spec()
                with patch.object(release_gate.launch_authority, 'MASTER_RELEASE_RECEIPT_SHA256', release_gate.sha256(self.receipt)):
                    with self.assertRaises(RuntimeError): release_gate.check(self.receipt, self.spec)
                self.base[key] = old


if __name__ == '__main__': unittest.main()
