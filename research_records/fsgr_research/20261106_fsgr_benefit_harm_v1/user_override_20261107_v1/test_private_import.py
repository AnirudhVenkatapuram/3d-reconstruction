import hashlib,sys,types,unittest
from pathlib import Path
from unittest.mock import patch
import row
class Tests(unittest.TestCase):
 def test_actual_sources_isolated_and_blocked(self):
  class Trainer:
   def __init__(self,*a,**k):raise AssertionError('trainer init')
   def setup(self,*a,**k):raise AssertionError('trainer setup')
  class Config:
   _target=Trainer
   output_dir=Path('old')
  tm=types.ModuleType('nerfstudio.engine.trainer');tm.Trainer=Trainer
  global_gate=types.ModuleType('release_gate');global_authority=types.ModuleType('launch_authority')
  with patch.dict(sys.modules,{'nerfstudio.engine.trainer':tm,'release_gate':global_gate,'launch_authority':global_authority}):
   for kind in ('nz','c'):
    path=row.PURE/('provider_'+kind+'.py');pin=hashlib.sha256(path.read_bytes()).hexdigest()
    mod=row.import_pinned(path,pin,'_private_test_'+kind)
    self.assertIs(sys.modules['release_gate'],global_gate);self.assertIs(sys.modules['launch_authority'],global_authority)
    result=mod.build_config(Config(),'/tmp/fake');self.assertIs(result._target.__bases__[0],Trainer)
    with self.assertRaisesRegex(RuntimeError,'NOT RELEASED'):mod.build({})
    if kind=='nz':
     self.assertIsNot(mod.release_gate,global_gate);self.assertIsNone(mod.release_gate.launch_authority.MASTER_RELEASE_RECEIPT_SHA256)
     with self.assertRaisesRegex(RuntimeError,'NOT RELEASED'):mod.release_gate.check('unused','unused')
 def test_wrong_source_hash_and_collision(self):
  path=row.PURE/'provider_nz.py'
  with self.assertRaises(ValueError):row.import_pinned(path,'0'*64,'_bad_source_test')
  with patch.dict(sys.modules,{'_collision_authority':types.ModuleType('_collision_authority')}):
   with self.assertRaises(ValueError):row.import_pinned(path,hashlib.sha256(path.read_bytes()).hexdigest(),'_collision')
if __name__=='__main__':unittest.main()
