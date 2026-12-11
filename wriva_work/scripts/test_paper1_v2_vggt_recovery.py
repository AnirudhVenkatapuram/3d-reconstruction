"""Ensure resource recovery never hides arbitrary calibration implementation bugs."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import paper1_v2_vggt_recovery as recovery


class RecoveryTest(unittest.TestCase):
    def test_only_memory_timeout_or_node_failure_are_retriable(self):
        with tempfile.TemporaryDirectory() as temp, patch.object(recovery, 'ROOT', Path(temp)):
            _, _, primary, _ = recovery.paths(0)
            primary.mkdir(parents=True)
            failure = primary / 'calibration_failed.json'
            with patch.object(recovery.subprocess, 'run') as run:
                run.return_value.stdout = 'FAILED\n'
                failure.write_text(json.dumps({'error': 'RuntimeError: source key shape mismatch'}))
                self.assertFalse(recovery.reason(0)[0])
                failure.write_text(json.dumps({'error': 'torch.OutOfMemoryError: CUDA out of memory'}))
                self.assertTrue(recovery.reason(0)[0])
                failure.unlink()
                run.return_value.stdout = 'TIMEOUT\n'
                self.assertTrue(recovery.reason(0)[0])
                (primary / 'calibration_complete.json').write_text('{}')
                self.assertEqual(recovery.reason(0), (False, 'primary complete'))

    def test_registry_prefers_complete_primary_and_keeps_recovery_separate(self):
        with tempfile.TemporaryDirectory() as temp, patch.object(recovery, 'ROOT', Path(temp)):
            _, _, primary, retry = recovery.paths(3)
            retry.mkdir(parents=True)
            (retry / 'calibration_complete.json').write_text('{}')
            recovery.registry()
            result = json.loads((Path(temp) / 'calibration_selected_paths.json').read_text())
            self.assertEqual(result['t04/100/vggt']['selected_calibration'], str(retry))
            primary.mkdir()
            (primary / 'calibration_complete.json').write_text('{}')
            recovery.registry()
            result = json.loads((Path(temp) / 'calibration_selected_paths.json').read_text())
            self.assertEqual(result['t04/100/vggt']['selected_calibration'], str(primary))


if __name__ == '__main__': unittest.main()
