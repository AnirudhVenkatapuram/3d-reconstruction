"""Simulated Slurm startup + real local CPU child; no Slurm/GPU job."""
import json
import os
from pathlib import Path
import signal
import sys
import tempfile
import unittest
from unittest.mock import patch
import allocation
import launcher
import watchdog


class CombinedTest(unittest.TestCase):
    def test_preflight_watchdog_and_post_terminal_accounting(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            for x in ('startup', 'leases', 'claims', 'audit'): (root / x).mkdir()
            child = root/'child.py'; child.write_text("print('cpu-only test')\n")
            budget = {'phase': 'B2_CORRECTNESS', 'cap_gpu_seconds': 14400, 'charged_gpu_seconds': 0,
                      'tasks': [{'task_id': 'B2_test', 'max_allocation_seconds': 1800}]}
            registry = {'project': 'fsgr_benefit_harm', 'central_array_id': '500', 'gpu_job_ids': ['500']}
            budget_path = root/'budget.json'; budget_path.write_text(json.dumps(budget))
            registry_path = root/'registry.json'; registry_path.write_text(json.dumps(registry))
            receipt_path, spec_path = root/'receipt.json', root/'spec.json'
            spec = {'phase': 'B2_CORRECTNESS', 'scientific_array_allowed': False, 'task_id': 'B2_test',
                'budget_manifest_sha256': allocation.sha(budget_path), 'project_registry_sha256': allocation.sha(registry_path),
                'envelope_sha256': allocation.sha(allocation.__file__), 'central_array_id': '500', 'array_task_id': 0,
                'work_source_path': launcher.__file__, 'work_source_sha256': allocation.sha(launcher.__file__),
                'startup_receipt_root': str(root/'startup'), 'gpu_lease_root': str(root/'leases'),
                'task_claim_root': str(root/'claims'), 'partition_exact': 'gpu', 'slurm_user': 'tester',
                'min_remaining_seconds': 10, 'shutdown_margin_seconds': 30, 'terminate_grace_seconds': 1,
                'master_receipt_path': str(receipt_path), 'spec_path': str(spec_path),
                'budget_path': str(budget_path), 'registry_path': str(registry_path),
                'python_executable': sys.executable, 'python_executable_sha256': watchdog.sha(sys.executable),
                'child_script': str(child), 'child_script_sha256': watchdog.sha(child),
                'source_and_input_sha256': {str(Path(watchdog.__file__).resolve()): watchdog.sha(watchdog.__file__),
                                             str(child.resolve()): watchdog.sha(child)},
                'provider_path': str(root/'unused-provider.py'), 'output_dir': str(root/'unused-output'),
                'work_dir': str(root)}
            spec_path.write_text(json.dumps(spec))
            receipt = {'decision': 'PASS_B1_RELEASE_B2_CORRECTNESS_ONLY', 'spec_sha256': allocation.sha(spec_path),
                       'project_inventory_complete': True, 'single_array_throttle': 2, 'central_array_id': '500'}
            receipt_path.write_text(json.dumps(receipt))
            def runner(argv):
                if argv[0] == 'squeue': return '500_0|RUNNING\n'
                if argv[-1] == '500': return 'JobId=500 ArrayTaskThrottle=2'
                if argv[-1] == '501': return ('JobId=501 Account=ml_at_uva Partition=gpu JobState=RUNNING '
                    'RunTime=00:02:00 TimeLimit=00:30:00 AllocTRES=gres/gpu=1 Restarts=0')
                raise AssertionError(argv)
            env = {'SLURM_JOB_ID': '501', 'SLURM_ARRAY_JOB_ID': '500', 'SLURM_ARRAY_TASK_ID': '0'}
            old_signal = signal.getsignal(signal.SIGALRM)
            with patch.object(allocation.launch_authority, 'MASTER_RELEASE_RECEIPT_SHA256', allocation.sha(receipt_path)), patch.object(allocation, 'command', runner), patch.dict(os.environ, env):
                result = allocation.guarded_start(receipt_path=receipt_path, spec_path=spec_path,
                    budget_path=budget_path, registry_path=registry_path, work=launcher.launch_child)
            self.assertEqual(result, 0)
            self.assertIs(signal.getsignal(signal.SIGALRM), old_signal)
            output = root/'startup/501_0'
            self.assertTrue((output/'STARTED.json').exists())
            self.assertTrue((output/'ALLOCATED.json').exists())
            self.assertTrue((output/'WATCHDOG_EXIT.json').exists())
            self.assertTrue((output/'FINISHED.json').exists())
            slot = root/'leases/slot0'
            owner = json.loads((slot/'OWNER.json').read_text())
            with patch.object(allocation, 'command', side_effect=['', '501|COMPLETED|210|cpu=4,gres/gpu=1|0:0\n']):
                evidence = allocation.release_terminal(slot, expected_owner=owner, audit_root=root/'audit')
            self.assertEqual(evidence['allocated_gpu_seconds'], 210)
            self.assertTrue((root/'claims/B2_test/OWNER.json').exists())


if __name__ == '__main__': unittest.main()
