"""Local CPU-only tests; mock scheduler and only signal own subprocesses."""
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import audit_cpu
import audit_terminal


class Tests(unittest.TestCase):
    def test_cpu_slurm_fields_and_gpu_refusal(self):
        raw = 'JobId=123 JobState=RUNNING Account=ml_at_uva Partition=standard-rivanna AllocTRES=cpu=1,mem=2G,node=1'
        fields = audit_cpu.slurm_fields(raw)
        with patch.dict(os.environ, {'CUDA_VISIBLE_DEVICES': ''}):
            audit_cpu.assert_cpu_job(fields, '123')
            fields['AllocTRES'] += ',gres/gpu:a6000=1'
            with self.assertRaisesRegex(RuntimeError, 'allocated GPU'):
                audit_cpu.assert_cpu_job(fields, '123')

    def test_local_parent_simulation(self):
        with tempfile.TemporaryDirectory() as td:
            report = audit_cpu.local_simulation(Path(td))
            self.assertNotIn('error', report)
            self.assertNotIn('cleanup_error', report)
            self.assertFalse(report['slurm_preemption_test'])
            self.assertEqual(report['child_report']['ppid'], report['parent_pid'])
            self.assertTrue((Path(td)/'local_sigterm/SIMULATION_RESULT.json').exists())
            print('local parent SIGTERM observation:', report['parent_kill_observation'],
                  'last process state:', report['child_after_samples'][-1]['state'])

    def test_terminal_accounting_requires_stopped_cpu_job(self):
        responses = [{'returncode': 0, 'stdout': ''},
                     {'returncode': 0, 'stdout': '123|COMPLETED|12|cpu=1,mem=2G|0:0|ml_at_uva|standard\n'}]
        with patch.object(audit_terminal, 'command', side_effect=responses):
            receipt = audit_terminal.audit('123')
        self.assertEqual(receipt['elapsed_seconds'], 12)
        self.assertFalse(receipt['gpu_used'])
        with patch.object(audit_terminal, 'command', return_value={'returncode': 0, 'stdout': '123|RUNNING\n'}):
            with self.assertRaisesRegex(RuntimeError, 'squeue'): audit_terminal.audit('123')

    def test_exclusive_receipts(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td)/'x.json'
            audit_cpu.write_once(path, {'status': 'first'})
            with self.assertRaises(FileExistsError): audit_cpu.write_once(path, {'status': 'overwrite'})
            self.assertEqual(json.loads(path.read_text())['status'], 'first')


if __name__ == '__main__': unittest.main()
