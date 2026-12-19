import ast,importlib.util,sys,types,unittest
from pathlib import Path
from unittest.mock import patch
ROOT=Path(__file__).resolve().parent
class Trainer:
 def __init__(self,*a,**k):raise AssertionError('Trainer instantiated')
 def setup(self,*a,**k):raise AssertionError('Trainer setup')
class Config:
 def __init__(self):self._target=Trainer;self.output_dir=Path('old');self.other={'items':[1,2]}
class Tests(unittest.TestCase):
 def load(self,name):
  p=ROOT/name;module_name='test_'+name.replace('.','_');spec=importlib.util.spec_from_file_location(module_name,p);mod=importlib.util.module_from_spec(spec);sys.modules[module_name]=mod
  trainer_mod=types.ModuleType('nerfstudio.engine.trainer');trainer_mod.Trainer=Trainer
  with patch.dict(sys.modules,{'release_gate':types.ModuleType('release_gate'),'nerfstudio.engine.trainer':trainer_mod}):spec.loader.exec_module(mod)
  return mod,trainer_mod
 def test_real_pure_factory_c_and_nz(self):
  for name,cls in [('provider_c.py','B2DiagnosticTrainer'),('provider_nz.py','NZDiagnosticTrainer')]:
   mod,tm=self.load(name);config=Config()
   with patch.dict(sys.modules,{'nerfstudio.engine.trainer':tm}):result=mod.build_config(config,'/tmp/draft')
   self.assertIsNot(result,config);self.assertIs(config._target,Trainer);self.assertEqual(config.output_dir,Path('old'));self.assertEqual(result._target.__qualname__,'build_config.<locals>.'+cls)
   self.assertEqual(result.output_dir,Path('/tmp/draft'));result.other['items'].append(3);self.assertEqual(config.other['items'],[1,2])
 def test_reject_wrong_target(self):
  for name in ('provider_c.py','provider_nz.py'):
   mod,tm=self.load(name);config=Config();config._target=object
   with patch.dict(sys.modules,{'nerfstudio.engine.trainer':tm}):
    with self.assertRaisesRegex(RuntimeError,'target'):mod.build_config(config,'/tmp/draft')
 def test_original_build_remains_blocked(self):
  for name in ('provider_c.py','provider_nz.py'):
   mod,_=self.load(name)
   with self.assertRaisesRegex(RuntimeError,'NOT RELEASED'):mod.build({})
 def test_source_gate_precedes_setup(self):
  for name in ('provider_c.py','provider_nz.py'):
   s=(ROOT/name).read_text();body=s[s.index('def build(spec):'):]
   self.assertLess(body.index('PROVIDER_IMPLEMENTATION_READY'),body.index('build_config(config, output)'))
   self.assertLess(body.index('verify_live_config(config, spec)'),body.index('config.setup('))
 def test_blocks_training_methods_without_trainer(self):
  for name in ('provider_c.py','provider_nz.py'):
   mod,tm=self.load(name)
   with patch.dict(sys.modules,{'nerfstudio.engine.trainer':tm}):target=mod.build_config(Config(),'/tmp/draft')._target
   with self.assertRaises(RuntimeError):target.train(None)
   with self.assertRaises(RuntimeError):target.train_iteration(None)
if __name__=='__main__':unittest.main()

class PrefixPreservationTests(unittest.TestCase):
 def test_v5_prefix_and_post_setup_code_unchanged(self):
  old=ROOT.parent/'b2_scientific_runner_20261107_v5'
  for filename in ('provider_c.py','provider_nz.py'):
   a=(old/filename).read_text();b=(ROOT/filename).read_text();marker='    trainer = config.setup(local_rank=0, world_size=1)'
   self.assertEqual(a[a.index(marker):],b[b.index(marker):]);self.assertIn("'training_prefix'",b[b.index(marker):])
