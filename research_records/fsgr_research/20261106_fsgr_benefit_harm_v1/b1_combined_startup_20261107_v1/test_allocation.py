"""CPU simulated scheduler tests; no submissions or CUDA execution."""
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import allocation as a


def fake_work(spec, output, deadline): return {'did_work': spec['task_id']}
def failing_work(spec, output, deadline): raise RuntimeError('simulated provider failure')


class Tests(unittest.TestCase):
    def test_duration_and_gpu_tres(self):
        self.assertEqual(a.seconds('1-02:03:04'), 93784)
        self.assertEqual(a.seconds('04:05'), 245)
        for bad in ('UNLIMITED', '2:65', '1-24:00:00'):
            with self.assertRaises(ValueError): a.seconds(bad)
        self.assertEqual(a.gpu_count('cpu=4,gres/gpu=1,gres/gpu:a6000=1'), 1)
        with self.assertRaises(ValueError): a.gpu_count('gres/gpu=1,gres/gpu:a6000=2')

    def test_budget_all_rows_and_prior_failures_count(self):
        manifest = {'phase': 'B2_CORRECTNESS', 'cap_gpu_seconds': 14400, 'charged_gpu_seconds': 500,
                    'tasks': [{'task_id': 'a', 'max_allocation_seconds': 600}, {'task_id': 'b', 'max_allocation_seconds': 1200}]}
        self.assertEqual(a.validate_budget(manifest, 'a'), 600)
        manifest['charged_gpu_seconds'] = 13000
        with self.assertRaisesRegex(RuntimeError, 'budget exceeded'): a.validate_budget(manifest, 'a')
        manifest['charged_gpu_seconds'] = 0
        manifest['tasks'].append(dict(manifest['tasks'][0]))
        with self.assertRaisesRegex(RuntimeError, 'duplicate'): a.validate_budget(manifest, 'a')

    def test_allocation_limits_and_restarts(self):
        row = a.fields('JobId=501 Account=ml_at_uva Partition=gpu JobState=RUNNING '
                       'RunTime=00:02:00 TimeLimit=00:30:00 AllocTRES=cpu=2,gres/gpu=1 Restarts=0')
        result = a.validate_job(row, job_id='501', partition='gpu', reserved_seconds=1800,
                                min_remaining_seconds=10, shutdown_margin_seconds=30)
        self.assertEqual(result['safe_remaining_seconds'], 1650)
        row['Restarts'] = '1'
        with self.assertRaisesRegex(RuntimeError, 'requeued'): a.validate_job(row, job_id='501', partition='gpu',
            reserved_seconds=1800, min_remaining_seconds=10, shutdown_margin_seconds=30)

    def test_array_and_registry_refusals(self):
        a.validate_array({'JobId': '500', 'ArrayTaskThrottle': '2'}, '500')
        with self.assertRaises(RuntimeError): a.validate_array({'JobId': '500', 'ArrayTaskThrottle': '3'}, '500')
        registry = {'project': 'fsgr_benefit_harm', 'central_array_id': '500', 'gpu_job_ids': ['500', '400']}
        info = a.validate_registry(registry, central_array_id='500', job_id='501', array_task_id='0',
                                   squeue_output='500_0|RUNNING\n500_1|RUNNING\n500_2|PENDING\n')
        self.assertFalse(info['unregistered_jobs_controlled'])
        with self.assertRaisesRegex(RuntimeError, 'more than two'): a.validate_registry(registry, central_array_id='500',
            job_id='501', array_task_id='0', squeue_output='500_0|RUNNING\n500_1|RUNNING\n500_2|RUNNING\n')
        with self.assertRaisesRegex(RuntimeError, 'other registered'): a.validate_registry(registry, central_array_id='500',
            job_id='501', array_task_id='0', squeue_output='500_0|RUNNING\n400|PENDING\n')
        a.validate_terminal_inventory(registry, '500', '400|FAILED\n')
        with self.assertRaises(RuntimeError): a.validate_terminal_inventory(registry, '500', '')

    def test_slots_claims_and_terminal_release(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            slot0, owner0 = a.reserve_slot(root, job_id='501', task_id='B2_a', registry_sha='a'*64)
            a.reserve_slot(root, job_id='502', task_id='B2_b', registry_sha='a'*64)
            with self.assertRaisesRegex(RuntimeError, 'both cooperative'): a.reserve_slot(root, job_id='503', task_id='B2_c', registry_sha='a'*64)
            with patch.object(a, 'command', side_effect=['501|RUNNING\n']):
                with self.assertRaisesRegex(RuntimeError, 'live scheduler'): a.release_terminal(slot0, expected_owner=owner0, audit_root=root)
            with patch.object(a, 'command', side_effect=['', '501|COMPLETED|120|cpu=4,gres/gpu=1|0:0\n']):
                evidence = a.release_terminal(slot0, expected_owner=owner0, audit_root=root)
                self.assertEqual(evidence['allocated_gpu_seconds'], 120)
            self.assertFalse(slot0.exists())
            claimroot = root / 'claims'; claimroot.mkdir()
            a.claim_task(claimroot, task_id='B2_a', job_id='501')
            with self.assertRaises(FileExistsError): a.claim_task(claimroot, task_id='B2_a', job_id='503')

    def test_deadline_raises(self):
        import time
        with patch.object(a.signal, 'getsignal', return_value=a.signal.SIG_DFL):
            with self.assertRaises(a.DeadlineExceeded):
                with a.deadline(1): time.sleep(2)

    def test_unknown_inherited_signal_fails_closed(self):
        with patch.object(a.signal, 'getsignal', return_value=None):
            with self.assertRaisesRegex(RuntimeError, 'unrecognized inherited'):
                with a.deadline(1): pass

    def test_unreleased_refuses(self):
        with self.assertRaisesRegex(RuntimeError, 'NOT RELEASED'): a.authorize('x', 'y', 'z')

    def test_startup_failure_receipt_and_retained_lease(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            for name in ('startup', 'leases', 'claims'): (root / name).mkdir()
            budget = {'phase': 'B2_CORRECTNESS', 'cap_gpu_seconds': 14400, 'charged_gpu_seconds': 0,
                      'tasks': [{'task_id': 'B2_test', 'max_allocation_seconds': 1800}]}
            registry = {'project': 'fsgr_benefit_harm', 'central_array_id': '500', 'gpu_job_ids': ['500']}
            budget_path = root / 'budget.json'; budget_path.write_text(json.dumps(budget))
            registry_path = root / 'registry.json'; registry_path.write_text(json.dumps(registry))
            spec = {'phase': 'B2_CORRECTNESS', 'scientific_array_allowed': False, 'task_id': 'B2_test',
                'budget_manifest_sha256': a.sha(budget_path), 'project_registry_sha256': a.sha(registry_path),
                'envelope_sha256': a.sha(a.__file__), 'central_array_id': '500', 'array_task_id': 0,
                'work_source_path': __file__, 'work_source_sha256': a.sha(__file__),
                'startup_receipt_root': str(root / 'startup'), 'gpu_lease_root': str(root / 'leases'),
                'task_claim_root': str(root / 'claims'), 'partition_exact': 'gpu', 'slurm_user': 'tester',
                'min_remaining_seconds': 10, 'shutdown_margin_seconds': 30, 'terminate_grace_seconds': 1,
                'master_receipt_path': str(root / 'receipt.json'), 'spec_path': str(root / 'spec.json'),
                'budget_path': str(budget_path), 'registry_path': str(registry_path)}
            spec_path = root / 'spec.json'; spec_path.write_text(json.dumps(spec))
            receipt = {'decision': 'PASS_B1_RELEASE_B2_CORRECTNESS_ONLY', 'spec_sha256': a.sha(spec_path),
                       'project_inventory_complete': True, 'single_array_throttle': 2, 'central_array_id': '500'}
            receipt_path = root / 'receipt.json'; receipt_path.write_text(json.dumps(receipt))
            def runner(argv):
                if argv[0] == 'squeue': return '500_0|RUNNING\n'
                if argv[-1] == '500': return 'JobId=500 ArrayTaskThrottle=2'
                if argv[-1] == '501': return ('JobId=501 Account=ml_at_uva Partition=gpu JobState=RUNNING '
                    'RunTime=00:02:00 TimeLimit=00:30:00 AllocTRES=gres/gpu=1 Restarts=0')
                raise AssertionError(argv)
            env = {'SLURM_JOB_ID': '501', 'SLURM_ARRAY_JOB_ID': '500', 'SLURM_ARRAY_TASK_ID': '0'}
            with patch.object(a.launch_authority, 'MASTER_RELEASE_RECEIPT_SHA256', a.sha(receipt_path)), patch.object(a, 'command', runner), patch.dict(os.environ, env):
                with self.assertRaisesRegex(RuntimeError, 'simulated provider failure'):
                    a.guarded_start(receipt_path=receipt_path, spec_path=spec_path, budget_path=budget_path,
                                    registry_path=registry_path, work=failing_work)
            output = root / 'startup/501_0'
            self.assertTrue((output / 'STARTED.json').exists())
            self.assertTrue((output / 'ALLOCATED.json').exists())
            self.assertTrue((output / 'FAILURE.json').exists())
            self.assertTrue((root / 'leases/slot0/OWNER.json').exists())
            self.assertTrue((root / 'claims/B2_test/OWNER.json').exists())


if __name__ == '__main__': unittest.main()
