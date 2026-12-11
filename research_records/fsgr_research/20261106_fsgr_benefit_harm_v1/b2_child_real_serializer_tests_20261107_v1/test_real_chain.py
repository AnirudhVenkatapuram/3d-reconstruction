import ast,copy,dataclasses,hashlib,importlib.util,json,sys,types,unittest
from pathlib import Path
from unittest.mock import patch

BASE=Path(__file__).resolve().parent.parent/'b2_child_source_integration_20261107_v1'
sys.path.insert(0,str(BASE))
import child_authority as auth,canonical_config as ser,config_lock,launch_authority
from compare import canonical
from test_child_chain_integration import Tests as Fixture

def digest(b):return hashlib.sha256(b).hexdigest()
def fh(p):return digest(Path(p).read_bytes())

def source_class(path,kind,Trainer):
 name='actual_provider_'+kind;ms=importlib.util.spec_from_file_location(name,path);mod=importlib.util.module_from_spec(ms);sys.modules[name]=mod
 with patch.dict(sys.modules,{'release_gate':types.ModuleType('release_gate')}):ms.loader.exec_module(mod)
 original=mod.build;tree=ast.parse(Path(path).read_text());fun=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='build');name={'C':'B2DiagnosticTrainer','NZ':'NZDiagnosticTrainer'}[kind];klass=next(n for n in fun.body if isinstance(n,ast.ClassDef) and n.name==name)
 fun.body=[klass,ast.Return(value=ast.Name(id=name,ctx=ast.Load()))];ast.fix_missing_locations(tree);exec(compile(ast.Module(body=[fun],type_ignores=[]),str(path),'exec'),vars(mod));mod.Trainer=Trainer;target=mod.build(None);mod.build=original
 return mod,target

class Tests(unittest.TestCase):
 def setUp(self):
  self.fixture=Fixture('test_full_fake_pipeline');self.fixture.setUp();self.addCleanup(self.fixture.doCleanups);self.f=self.fixture
  trainer_mod=types.ModuleType('nerfstudio.engine.trainer');trainer_mod.__file__=str(self.f.tr)
  Trainer=type('Trainer',(),{'__module__':'nerfstudio.engine.trainer'});trainer_mod.Trainer=Trainer
  TrainerConfig=dataclasses.make_dataclass('TrainerConfig',[('_target',object),('output_dir',Path),('other',int)],namespace={'__module__':'nerfstudio.engine.trainer'});trainer_mod.TrainerConfig=TrainerConfig
  self.Trainer=Trainer;self.TrainerConfig=TrainerConfig;self.modules=patch.dict(sys.modules,{'nerfstudio.engine.trainer':trainer_mod});self.modules.start();self.addCleanup(self.modules.stop)
 def prepare(self,kind):
  f=self.f;provider=BASE/('provider_c.py' if kind=='C' else 'provider_nz.py');arm='C00' if kind=='C' else 'N';mod,target=source_class(provider,kind,self.Trainer)
  source=json.loads(f.source.read_text());source['providers']={k:{'path':str(BASE/v),'sha256':fh(BASE/v)} for k,v in [('C','provider_c.py'),('NZ','provider_nz.py')]};f.source.write_text(json.dumps(source))
  config=self.TrainerConfig(target,f.output,1)
  # First derive the actual target descriptor only in a temporarily valid chain,
  # then freeze its exact value into the fake row/contract and rebuild the chain.
  def rewrite_row():
   f.row['arm']=arm;f.row['source_and_input_sha256']={str(p):fh(p) for p in (f.serializer,f.source,BASE/'provider_c.py',BASE/'provider_nz.py',f.tr)}
   (f.d/'row').write_text(json.dumps(f.row));(f.d/'receipt').write_text(json.dumps({'decision':'PASS_B2_CORRECTNESS_RELEASE_FIXED_ARRAY','spec_sha256':fh(f.d/'row')}))
  rewrite_row()
  with patch.object(launch_authority,'MASTER_RELEASE_RECEIPT_SHA256',fh(f.d/'receipt')),auth.verified_child_context(f.d/'receipt',f.d/'row'),ser.source_authority():active=ser.canonical(config)
  paused=copy.deepcopy(active);paused['fields'][0][1]={'kind':'paused'};paused['fields'][1][1]={'kind':'path','value':'old'};h=digest(canonical(paused));j=json.dumps({'event':'FULL_CONFIG','status':'PASS','sha256':h,'canonical':paused}).encode()+b'\n';(f.d/'journal').write_bytes(j)
  rows=[{'task_id':f'{cap}_s{seed}_{a}','status':'PASS','returncode':0,'config_sha256':h,'journal_sha256':digest(j)} for cap in ('t02','t04') for seed in (42,43) for a in ('N','Z','C00','C10','C01','C11')];(f.d/'baseline').write_text(json.dumps({'status':'PASS','job_id':'22617004','rows':rows}));basehash=fh(f.d/'baseline')
  replacements={'_target':{'before':paused['fields'][0][1],'after':active['fields'][0][1]},'output_dir':{'before':paused['fields'][1][1],'after':active['fields'][1][1]}}
  (f.d/'contract').write_text(json.dumps({'task_id':f't02_s42_{arm}','receipt_sha256':basehash,'receipt_path':str(f.d/'baseline'),'journal_path':str(f.d/'journal'),'replacements':replacements}))
  f.row['config_contract_sha256']=fh(f.d/'contract');f.row['active_config_sha256']=digest(canonical(active));rewrite_row()
  return mod,target,config,basehash
 def verify(self,config,basehash):
  f=self.f
  with patch.object(launch_authority,'MASTER_RELEASE_RECEIPT_SHA256',fh(f.d/'receipt')),patch.object(config_lock,'PAUSED_RECEIPT_SHA256',basehash),auth.verified_child_context(f.d/'receipt',f.d/'row'),ser.source_authority():return config_lock.verify_live_config(config,f.row)
 def test_c_and_nz_real_serializer(self):
  for kind in ('C','NZ'):
   _,_,config,basehash=self.prepare(kind);self.assertEqual(self.verify(config,basehash)['status'],'MATCH_NOT_RELEASE')
 def test_method_spoof_rejected(self):
  _,target,config,basehash=self.prepare('C');target.train=lambda *args:None
  with self.assertRaises(ValueError):self.verify(config,basehash)
 def test_config_mutation_rejected(self):
  _,_,config,basehash=self.prepare('NZ');config.other=2
  with self.assertRaises(ValueError):self.verify(config,basehash)
 def test_unapproved_local_target_rejected(self):
  _,_,config,basehash=self.prepare('C')
  class Other:pass
  config._target=Other
  with self.assertRaises(ValueError):self.verify(config,basehash)
if __name__=='__main__':unittest.main()
