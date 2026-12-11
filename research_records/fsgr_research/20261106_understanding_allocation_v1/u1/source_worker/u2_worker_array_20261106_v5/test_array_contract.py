import os,tempfile,types,unittest
from pathlib import Path
from unittest.mock import patch
import prepare_array,array_entry,run_probe
from worker_skeleton import NotReleased
class Tests(unittest.TestCase):
 def test_single_throttled_array_and_cap(self):
  with tempfile.TemporaryDirectory() as d:
   p=Path(d)/'probe.slurm';p.write_text('x');m={'phase':'U2','mode':'correctness','probes':[{'max_gpu_seconds':1800} for _ in range(8)]}
   cmd=prepare_array.plan(m,{'shared_preparation_max_gpu_seconds':0},p,d);self.assertIn('--array=0-7%2',cmd);self.assertIn('--time=30',cmd)
   with self.assertRaises(NotReleased):prepare_array.plan(m,{'shared_preparation_max_gpu_seconds':1},p,d)
 def test_owner_and_input_locks_are_bound(self):
  import hashlib,json
  with tempfile.TemporaryDirectory() as d:
   root=Path(d);task='U2-t02-42-0-A';ident='U2-probe-a';lock={'sources':{'/s':'a'*64},'inputs':{'/i':'b'*64}}
   lock_path=root/'lock.json';lock_path.write_text(json.dumps(lock));lock_sha=hashlib.sha256(lock_path.read_bytes()).hexdigest()
   owner=root/ident/task/'OWNER.json';owner.parent.mkdir(parents=True);owner.write_text(json.dumps({'task_id':task,'lock':lock}));owner_sha=hashlib.sha256(owner.read_bytes()).hexdigest()
   m={'probes':[{'id':ident,'task_id':task}]};spec={'input_locks':{task:{'path':str(lock_path),'sha256':lock_sha}},'probe_owner_sha256':{ident:owner_sha}}
   prepare_array.verify_prepared_inputs(m,spec,root=root)
   owner.write_text('{}')
   with self.assertRaises(NotReleased):prepare_array.verify_prepared_inputs(m,spec,root=root)
 def test_array_index_and_dispatch(self):
  trust={'manifest_path':'/m','manifest_sha256':'a'*64};m={'phase':'U2','mode':'correctness','probes':[{'id':'U2-probe-a'},{'id':'U2-probe-b'}]}
  with patch.dict(os.environ,{'SLURM_ARRAY_TASK_ID':'1'},clear=True),patch.object(array_entry,'TRUST_PATH',types.SimpleNamespace(read_text=lambda:__import__('json').dumps(trust))),patch.object(array_entry,'_read_pinned',return_value=m),patch.object(array_entry,'run_probe') as run:
   array_entry.main();run.assert_called_once_with('U2-probe-b')
 def test_array_job_identity_and_collector_device_key(self):
  self.assertEqual(run_probe.slurm_identity({'SLURM_JOB_ID':'54321','SLURM_ARRAY_JOB_ID':'123','SLURM_ARRAY_TASK_ID':'7'}),('54321','123_7'))
  self.assertEqual(run_probe.slurm_identity({'SLURM_JOB_ID':'321'}),('321','321'))
  with self.assertRaises(NotReleased):run_probe.slurm_identity({'SLURM_JOB_ID':'321','SLURM_ARRAY_JOB_ID':'123'})
  rec=run_probe.device_receipt('U2-probe-a','U2-t02-42-0-A','123_7','54321','gpu','a'*64,'b'*64,'NVIDIA RTX A6000')
  self.assertEqual((rec['slurm_id'],rec['gpu_type'],rec['account']),('123_7','NVIDIA RTX A6000','ml_at_uva'))
if __name__=='__main__':unittest.main()
