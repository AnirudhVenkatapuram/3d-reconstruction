import unittest
from campaign_worker import all_rows
from phase_contract import assess_gate,parse_sacct,audit_array,CHECKS

def spec():return dict(phase='U2',array_count=64,array_throttle=2,gpu_hour_cap=68,max_probe_count=8,probe_gpu_hour_cap=4)
def correct():return dict(status='PASS',checks={x:True for x in CHECKS},probe_jobs=['1','2'])
PROBES='1|COMPLETED|60|gres/gpu=1|0:0\n2|COMPLETED|60|gres/gpu=1|0:0'
def line(i,state='COMPLETED',seconds=60,tres='gres/gpu=1',exit='0:0'):return f'123_{i}|{state}|{seconds}|{tres}|{exit}'
def receipts():return {r['task_id']:dict(task_id=r['task_id'],slurm_id=f'123_{i}',status='COMPLETE_VALID',gpu_type='NVIDIA RTX A6000',audit_pass=True) for i,r in enumerate(all_rows())}
class Tests(unittest.TestCase):
    def test_gate_never_launches_and_fails_other_gpu(self):
        good=assess_gate(spec(),correct(),dict(snapshot_complete=True,project_gpu_jobs=[]),PROBES);self.assertEqual(good['status'],'ELIGIBLE_FOR_MASTER_REVIEW');self.assertFalse(good['launch_allowed'])
        self.assertEqual(assess_gate(spec(),correct(),dict(snapshot_complete=True,project_gpu_jobs=['4']),PROBES)['status'],'FAIL_CLOSED')
        broken=correct();del broken['checks']['adc_absgrad_separation'];self.assertEqual(assess_gate(spec(),broken,dict(snapshot_complete=True,project_gpu_jobs=[]),PROBES)['status'],'FAIL_CLOSED')
        self.assertEqual(assess_gate(spec(),correct(),dict(snapshot_complete=True,project_gpu_jobs=[]),'')['status'],'FAIL_CLOSED')
        bad=spec();bad['array_throttle']=4;self.assertEqual(assess_gate(bad,correct(),dict(snapshot_complete=True,project_gpu_jobs=[]),PROBES)['status'],'FAIL_CLOSED')
    def test_all_rows_cost_and_valid_accounting(self):
        result=audit_array('123','\n'.join(line(i) for i in range(64)),receipts(),'900|COMPLETED|3600|gres/gpu=1|0:0',['900'])
        self.assertEqual(result['status'],'ACCOUNTED');self.assertEqual(result['allocated_gpu_seconds'],7440);self.assertFalse(result['launch_allowed'])
    def test_pending_is_not_failure_and_absent_accounting_gap(self):
        text='\n'.join([line(0,'PENDING',0,''),*(line(i) for i in range(1,63))])
        result=audit_array('123',text,receipts(),'900|COMPLETED|0|gres/gpu=1|0:0',['900'])
        self.assertEqual(result['active'],1);self.assertEqual(result['outcomes'][0]['status'],'PENDING_OR_RUNNING')
        self.assertTrue(any('123_63' in x for x in result['gaps']))
    def test_reject_invalid_gpu_status_and_extra_rows(self):
        text='\n'.join([line(0,'FAILED',60,'gres/gpu=1','1:0'),*(line(i) for i in range(1,64)),line(65)])
        r=audit_array('123',text,receipts(),'900|COMPLETED|0|gres/gpu=1|0:0',['900']);self.assertEqual(r['status'],'INCOMPLETE_OR_GAP');self.assertTrue(any('invalid claimed complete' in x for x in r['gaps']))
        self.assertTrue(any('unexpected accounting jobs' in x for x in r['gaps']))
    def test_complete_requires_allocated_gpu_and_positive_accounted_time(self):
        for seconds,tres in ((0,''),(0,'gres/gpu=1'),(60,'')):
            text='\n'.join([line(0,seconds=seconds,tres=tres),*(line(i) for i in range(1,64))])
            result=audit_array('123',text,receipts(),'900|COMPLETED|60|gres/gpu=1|0:0',['900'])
            self.assertEqual(result['outcomes'][0]['status'],'INVALID_RECEIPT')
            self.assertEqual(result['status'],'INCOMPLETE_OR_GAP')
    def test_cap_missing_gpu_and_duplicate(self):
        text='\n'.join([line(0,'COMPLETED',60,''),*(line(i) for i in range(1,64))])
        r=audit_array('123',text,receipts(),f'900|COMPLETED|{68*3600}|gres/gpu=1|0:0',['900']);self.assertTrue(any('GPU allocation' in x for x in r['gaps']));self.assertTrue(any('cap exceeded' in x for x in r['gaps']))
        with self.assertRaises(ValueError):parse_sacct(line(0)+'\n'+line(0))
