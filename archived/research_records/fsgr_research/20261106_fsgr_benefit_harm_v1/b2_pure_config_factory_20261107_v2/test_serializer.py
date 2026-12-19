import hashlib,json,sys,tempfile,types,unittest
from pathlib import Path
from unittest.mock import patch
import canonical_config as c
from test_factory import Tests as FactoryTests,Config,Trainer
class Tests(unittest.TestCase):
 def test_real_factory_targets_strictly_serialize(self):
  with tempfile.TemporaryDirectory() as t:
   d=Path(t);fake=d/'trainer.py';fake.write_text('fake base');spec=json.loads(c.SPEC_PATH.read_text());spec['trainer']={'path':str(fake),'sha256':hashlib.sha256(fake.read_bytes()).hexdigest()};sp=d/'spec';sp.write_text(json.dumps(spec));digest=hashlib.sha256(sp.read_bytes()).hexdigest()
   source_mod=types.ModuleType(Trainer.__module__);source_mod.__file__=str(fake)
   for filename in ('provider_c.py','provider_nz.py'):
    factory=FactoryTests();mod,tm=factory.load(filename)
    with patch.dict(sys.modules,{'nerfstudio.engine.trainer':tm,Trainer.__module__:source_mod}),patch.object(c,'SPEC_PATH',sp),patch.object(c,'TRUSTED_SPEC_SHA256',digest):
     target=mod.build_config(Config(),'/tmp/draft')._target
     with c.source_authority():
      self.assertFalse(c.canonical(target)['execution_authority']);target.train=lambda *args:None
      with self.assertRaises(ValueError):c.canonical(target)
 def test_authority_closed(self):
  with self.assertRaises(RuntimeError):
   with c.source_authority():pass
if __name__=='__main__':unittest.main()
