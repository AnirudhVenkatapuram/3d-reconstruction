import contextlib,hashlib,os,sys,types,unittest
from pathlib import Path
from unittest.mock import patch
import matrix,row
class Tests(unittest.TestCase):
 def test_matrix_closed_and_cuda(self):
  with patch.dict(os.environ,{'CUDA_VISIBLE_DEVICES':''}),patch.object(matrix,'MANIFEST_SHA256',None):
   with self.assertRaisesRegex(RuntimeError,'no independently frozen'):matrix.run('fake')
  with patch.dict(os.environ,{'CUDA_VISIBLE_DEVICES':'0'}):
   with self.assertRaises(ValueError):matrix.run('fake')
 def test_chain_fake_no_trainer_setup(self):
  class Trainer:
   def __init__(self):raise AssertionError('real init')
   def setup(self):raise AssertionError('real setup')
  module=types.ModuleType('nerfstudio.engine.trainer');module.Trainer=Trainer
  prior={'kind':'dataclass','class':'nerfstudio.engine.trainer.TrainerConfig','fields': [['_target',{'kind':'paused'}],['output_dir',{'kind':'path','value':'old'}],['other',1]]}
  active={'kind':'dataclass','class':'nerfstudio.engine.trainer.TrainerConfig','fields': [['_target',{'kind':'active'}],['output_dir',{'kind':'path','value':'new'}],['other',1]]}
  spec={'arm':'C00','audit_source_spec_sha256':hashlib.sha256((row.PURE/'SOURCE_SPEC.json').read_bytes()).hexdigest()};events=[]
  def constructor(s):
   with self.assertRaisesRegex(RuntimeError,'FORBIDDEN'):Trainer()
   with self.assertRaisesRegex(RuntimeError,'FORBIDDEN'):Trainer.setup(None)
   return object(),{'status':'FAKE'}
  provider=types.SimpleNamespace(build_config=lambda config,out:object())
  with patch.dict(sys.modules,{'nerfstudio.engine.trainer':module}),patch.object(row.audit_bridge,'construct_in_subprocess',side_effect=constructor),patch.object(row,'import_pinned',return_value=provider),patch.object(row.serializer,'source_authority',return_value=contextlib.nullcontext()),patch.object(row.serializer,'canonical',return_value=active),patch.object(row,'paused',return_value=prior):
   self.assertEqual(row.go(spec,'t02_s42_C00','unused',events.append)['status'],'MATCH_NOT_RELEASE')
  self.assertEqual(events[-1]['status'],'AUDIT_ONLY_NOT_RELEASE')
 def test_missing_source_spec_lock(self):
  class Trainer:pass
  module=types.ModuleType('nerfstudio.engine.trainer');module.Trainer=Trainer
  with patch.dict(sys.modules,{'nerfstudio.engine.trainer':module}):
   with self.assertRaises(ValueError):row.go({'arm':'N','audit_source_spec_sha256':'bad'},'t02_s42_N','unused',lambda x:None)
if __name__=='__main__':unittest.main()
