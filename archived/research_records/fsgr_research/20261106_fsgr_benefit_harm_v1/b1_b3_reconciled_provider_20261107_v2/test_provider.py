import contextlib,json,sys,types,unittest
from pathlib import Path
from unittest.mock import patch
import provider
class Trainer:
 def __init__(self,*a,**k):raise AssertionError('trainer init')
 def setup(self,*a,**k):raise AssertionError('trainer setup')
class Config:
 def __init__(self):self._target=Trainer;self.output_dir=Path('old');self.pipeline=types.SimpleNamespace(model=types.SimpleNamespace(densify_saliency_lambda=0,max_gaussians=0))
class Tests(unittest.TestCase):
 def setUp(self):self.old=set(sys.modules)
 def tearDown(self):
  for name in set(sys.modules)-self.old:
   if name.startswith('_b3_reconciled_'):sys.modules.pop(name,None)
 def test_actual_source_origins_no_shadow(self):
  bad_resource=types.ModuleType('resource_guard');bad_route=types.ModuleType('route_contract');bad_catalog=types.ModuleType('catalog')
  with patch.dict(sys.modules,{'resource_guard':bad_resource,'route_contract':bad_route,'catalog':bad_catalog}):
   mods=provider.load_candidate_sources();spec=json.loads(provider.SOURCE_SPEC.read_text())
   for name,module in mods.items():self.assertEqual(Path(module.__file__).resolve(),Path(spec['sources'][name]['path']).resolve())
   self.assertIs(sys.modules['resource_guard'],bad_resource);self.assertIs(sys.modules['route_contract'],bad_route);self.assertIs(sys.modules['catalog'],bad_catalog)
   self.assertIs(mods['route_adapter'].choose_route,mods['route_contract'].choose_route);self.assertIs(mods['runtime_binding'].stat_signature,mods['catalog'].stat_signature)
   deps=provider.make_fixture_deps(mods,default_class=object,feature_factory=lambda:None,rng_state=lambda:None,restore_rng=lambda:None,state_digest=lambda:None,after_location='after',teacher_spec={})
   self.assertIs(deps['resource_guard'],mods['resource'].guarded_callbacks);self.assertIs(deps['map_training'],mods['map_training'].install_map_training);self.assertIs(deps['route_adapter'],mods['route_adapter'].CandidateRouteAdapter)
 def test_actual_factory_cs_and_config(self):
  mods=provider.load_candidate_sources();tm=types.ModuleType('nerfstudio.engine.trainer');tm.Trainer=Trainer
  with patch.dict(sys.modules,{'nerfstudio.engine.trainer':tm}):
   old=Config();cfg,receipt=provider.prepare_config(old,'/tmp/b3_draft/trainer',arm='CS',context='shifted',provider=mods['provider_c'])
  self.assertEqual(receipt['base_arm'],'C11');self.assertEqual(receipt['after_restore_map_lambda'],.25);self.assertEqual(cfg.output_dir,Path('/tmp/b3_draft/trainer'));self.assertIs(old._target,Trainer);self.assertEqual(cfg.pipeline.model.densify_saliency_lambda,0)
  with self.assertRaises(ValueError):provider.prepare_config(old,'relative',arm='CS',context='shifted',provider=mods['provider_c'])
 def test_source_mismatch_and_runtime_block(self):
  spec=json.loads(provider.SOURCE_SPEC.read_text());spec['sources']['resource']['sha256']='0'*64
  with self.assertRaises(ValueError):provider.load('fake_bad',spec['sources']['resource'])
  with self.assertRaisesRegex(RuntimeError,'NOT RELEASED'):provider.open_runtime()
 def test_teacher_authority_remains_blocked(self):
  mods=provider.load_candidate_sources()
  with self.assertRaisesRegex(RuntimeError,'NOT RELEASED'):mods['teacher_attest'].verify(object(),{})
 def test_actual_step_order_first_iteration(self):
  mods=provider.load_candidate_sources();seen=[]
  class Model:step=1001
  class Pipeline:
   model=Model()
   def train(self):seen.append('train')
  class Callback:
   def run_callback_at_location(self,step,place):seen.append(place)
  tr=types.SimpleNamespace(step=None,train_lock=contextlib.nullcontext(),pipeline=Pipeline(),callbacks=[Callback()])
  def iteration(t,step):seen.append('iteration')
  def boundary(step):seen.append('boundary');raise RuntimeError('stop fabricated test')
  with self.assertRaisesRegex(RuntimeError,'stop fabricated'):provider.run_schedule_fixture(mods['fit_core'],tr,iteration,'before','after',boundary)
  self.assertEqual(tr.step,1001);self.assertEqual(seen,['train','before','iteration','after','boundary'])
if __name__=='__main__':unittest.main()
