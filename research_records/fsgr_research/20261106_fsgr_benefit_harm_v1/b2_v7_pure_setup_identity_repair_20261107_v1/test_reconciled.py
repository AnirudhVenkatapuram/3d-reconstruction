import hashlib,importlib.util,json,sys,tempfile,types,unittest
from pathlib import Path
from unittest.mock import patch
import canonical_config as c
ROOT=Path(__file__).resolve().parent
class Trainer:
 def __init__(self,*a,**k):raise AssertionError('trainer init')
 def setup(self,*a,**k):raise AssertionError('trainer setup')
class Config:
 def __init__(self):self._target=Trainer;self.output_dir=Path('old');self.other={'x':[1]}
class Tests(unittest.TestCase):
 def load(self,name):
  module_name='_reconciled_test_'+name.replace('.','_');spec=importlib.util.spec_from_file_location(module_name,ROOT/name);mod=importlib.util.module_from_spec(spec);sys.modules[module_name]=mod;spec.loader.exec_module(mod);return mod
 def test_actual_pure_factories_and_strict_serializer(self):
  with tempfile.TemporaryDirectory() as d:
   base=Path(d)/'trainer.py';base.write_text('fake trainer');spec=json.loads(c.SPEC_PATH.read_text());spec['trainer']={'path':str(base),'sha256':hashlib.sha256(base.read_bytes()).hexdigest()};sp=Path(d)/'source.json';sp.write_text(json.dumps(spec));pin=hashlib.sha256(sp.read_bytes()).hexdigest()
   source=types.ModuleType(Trainer.__module__);source.__file__=str(base);tm=types.ModuleType('nerfstudio.engine.trainer');tm.Trainer=Trainer
   with patch.object(c,'SPEC_PATH',sp),patch.dict(sys.modules,{'nerfstudio.engine.trainer':tm,Trainer.__module__:source}):
    for filename in ('provider_c.py','provider_nz.py'):
     mod=self.load(filename);cfg=Config();result=mod.build_config(cfg,'/tmp/fake');self.assertIs(cfg._target,Trainer);self.assertEqual(cfg.output_dir,Path('old'))
     with c.source_authority(pin):
      self.assertFalse(c.canonical(result._target)['execution_authority']);result._target.train=lambda *a:None
      with self.assertRaises(ValueError):c.canonical(result._target)
     with self.assertRaises(RuntimeError):mod.build({})
 def test_bad_source_pin(self):
  with self.assertRaises(ValueError):
   with c.source_authority('0'*64):pass
 def test_prefix_source_and_lock_order(self):
  old=ROOT.parent/'b2_scientific_runner_20261107_v7'
  for name in ('provider_c.py','provider_nz.py'):
   a=(old/name).read_text();b=(ROOT/name).read_text();marker='    trainer = config.setup(local_rank=0, world_size=1)';self.assertEqual(a[a.index(marker):],b[b.index(marker):]);self.assertLess(b.index('verify_live_config(config, spec)'),b.index(marker));self.assertIn('PROVIDER_IMPLEMENTATION_READY = False',b)
if __name__=='__main__':unittest.main()
