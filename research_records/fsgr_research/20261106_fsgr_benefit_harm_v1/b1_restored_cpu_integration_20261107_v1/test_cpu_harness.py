"""Synthetic CPU integration only, not actual pretrained teacher/GPU data."""
import os
import unittest
from unittest.mock import patch
import cpu_harness


class HarnessTest(unittest.TestCase):
    def test_four_arm_actual_trainer_iteration(self):
        with patch.dict(os.environ, {'CUDA_VISIBLE_DEVICES': ''}):
            result = cpu_harness.run_comparison()
        self.assertEqual(result['status'], 'PASS_SYNTHETIC_CPU_ONLY')
        self.assertEqual(result['paired_checks'], 30)
        self.assertFalse(result['scientific_result'])

    def test_tampered_sidecar_fails_before_fit(self):
        with patch.dict(os.environ, {'CUDA_VISIBLE_DEVICES': ''}):
            with self.assertRaisesRegex(RuntimeError, 'checkpoint/sidecar changed'):
                cpu_harness.run_arm('C10', tamper_sidecar=True)

    def test_cuda_must_be_hidden(self):
        with patch.dict(os.environ, {'CUDA_VISIBLE_DEVICES': '0'}):
            with self.assertRaisesRegex(RuntimeError, 'CUDA-hidden'):
                cpu_harness.run_arm('C10')


if __name__ == '__main__': unittest.main()
