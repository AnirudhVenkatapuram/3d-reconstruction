import hashlib,json,os,sys,tempfile,types,unittest
from pathlib import Path
from unittest.mock import patch
import matrix,row
class Tests(unittest.TestCase):
 def test_fixed_matrix(self):
  self.assertEqual(matrix.sha(matrix.ROOT/'AUDIT_INPUTS.json'),matrix.MANIFEST_SHA256);self.assertEqual(matrix.sha(matrix.ROOT/'TEST_AUTHORITY_CPU_ONLY.json'),matrix.TEST_AUTHORITY_SHA256);self.assertEqual(len(matrix.TASKS),24)
  with patch.dict(os.environ,{'CUDA_VISIBLE_DEVICES':'0'}):
   with self.assertRaises(ValueError):matrix.run('fake')
 def test_both_repeats_and_failure_retained(self):
  class Trainer:
   def __init__(self):raise AssertionError('init')
   def setup(self):raise AssertionError('setup')
  tm=types.ModuleType('nerfstudio.engine.trainer');tm.Trainer=Trainer;events=[]
  def constructor(spec):
   with self.assertRaisesRegex(RuntimeError,'FORBIDDEN'):Trainer()
   with self.assertRaisesRegex(RuntimeError,'FORBIDDEN'):Trainer.setup(None)
   return object(),{'status':'FAKE'}
  provider=types.SimpleNamespace(build_config=lambda c,o:object())
  def verify(cfg,spec):
   if '_r1_' in spec['task_id']:raise ValueError('synthetic failure')
   return {'status':'MATCH_NOT_RELEASE'}
  with patch.dict(sys.modules,{'nerfstudio.engine.trainer':tm}),patch.object(row.audit_bridge,'construct_in_subprocess',side_effect=constructor),patch.object(row,'import_pinned',return_value=provider),patch.object(row.layout,'validate_config'),patch.object(row.config_lock,'verify_live_config',side_effect=verify):
   with self.assertRaisesRegex(RuntimeError,'1 repeat'):row.go({'capture':'t02','seed':42,'arm':'C00'},'t02_s42_C00',matrix.ROOT/'TEST_AUTHORITY_CPU_ONLY.json',events.append)
  repeats=[e for e in events if e['event']=='REPEAT_COMPARISON'];self.assertEqual([e['status'] for e in repeats],['PASS_AUDIT_NOT_RELEASE','ERROR']);self.assertIn('synthetic failure',repeats[1]['error'])
 def test_48_contracts_and_scope(self):
  data=json.loads((matrix.ROOT/'TEST_AUTHORITY_CPU_ONLY.json').read_text());self.assertEqual(len(data['rows']),48);self.assertEqual(data['scope'],'CPU_TEST_ONLY_NO_RELEASE')
if __name__=='__main__':unittest.main()
