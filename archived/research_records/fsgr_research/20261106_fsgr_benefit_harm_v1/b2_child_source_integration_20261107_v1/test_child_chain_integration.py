import copy,hashlib,json,tempfile,unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import child_authority as auth, canonical_config as ser, config_lock, launch_authority
from compare import canonical

def digest(raw):return hashlib.sha256(raw).hexdigest()
def fh(path):return digest(Path(path).read_bytes())
class Tests(unittest.TestCase):
 def setUp(self):
  self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup);self.d=Path(self.tmp.name);d=self.d
  self.serializer=d/'serializer';self.serializer.write_text('fake serializer');self.c=d/'c';self.c.write_text('fake c');self.nz=d/'nz';self.nz.write_text('fake nz');self.tr=d/'trainer';self.tr.write_text('fake base')
  self.source=d/'source';source={'status':'SOURCE_IDENTITY_CANDIDATE_NOT_EXECUTION_RELEASE','providers':{'C':{'path':str(self.c),'sha256':fh(self.c)},'NZ':{'path':str(self.nz),'sha256':fh(self.nz)}},'trainer':{'path':str(self.tr),'sha256':fh(self.tr)}};self.source.write_text(json.dumps(source))
  self.output=d/'out';self.paused={'kind':'dataclass','class':'nerfstudio.engine.trainer.TrainerConfig','fields': [['_target',{'kind':'paused'}],['output_dir',{'kind':'path','value':'old'}],['other',{'x':1}]]};self.active=copy.deepcopy(self.paused);self.active['fields'][0][1]={'kind':'active'};self.active['fields'][1][1]={'kind':'path','value':str(self.output)}
  h=digest(canonical(self.paused));j=json.dumps({'event':'FULL_CONFIG','status':'PASS','sha256':h,'canonical':self.paused}).encode()+b'\n';(d/'journal').write_bytes(j)
  rows=[{'task_id':f'{cap}_s{seed}_{arm}','status':'PASS','returncode':0,'config_sha256':h,'journal_sha256':digest(j)} for cap in ('t02','t04') for seed in (42,43) for arm in ('N','Z','C00','C10','C01','C11')];(d/'baseline').write_text(json.dumps({'status':'PASS','job_id':'22617004','rows':rows}));self.basehash=fh(d/'baseline')
  replacements={'_target':{'before':self.paused['fields'][0][1],'after':self.active['fields'][0][1]},'output_dir':{'before':self.paused['fields'][1][1],'after':self.active['fields'][1][1]}}
  (d/'contract').write_text(json.dumps({'task_id':'t02_s42_C00','receipt_sha256':self.basehash,'receipt_path':str(d/'baseline'),'journal_path':str(d/'journal'),'replacements':replacements}))
  pins={str(p):fh(p) for p in (self.serializer,self.source,self.c,self.nz,self.tr)};self.row={'status':'FROZEN_B2_SCIENTIFIC','phase':'B2','capture':'t02','seed':42,'arm':'C00','setup_output_dir':str(self.output),'config_contract_path':str(d/'contract'),'config_contract_sha256':fh(d/'contract'),'active_config_sha256':digest(canonical(self.active)),'source_and_input_sha256':pins};(d/'row').write_text(json.dumps(self.row));(d/'receipt').write_text(json.dumps({'decision':'PASS_B2_CORRECTNESS_RELEASE_FIXED_ARRAY','spec_sha256':fh(d/'row')}))
  for p in [patch.object(auth,'SERIALIZER',self.serializer),patch.object(auth,'CORE_NAMES',()),patch.object(auth,'SOURCE_SPEC',self.source),patch.object(ser,'SPEC_PATH',self.source),patch.object(auth,'EXECUTION_BLOCKED',False),patch.object(launch_authority,'MASTER_RELEASE_RECEIPT_SHA256',fh(d/'receipt')),patch.object(config_lock,'PAUSED_RECEIPT_SHA256',self.basehash)]:p.start();self.addCleanup(p.stop)
 def check(self,config=None):
  with auth.verified_child_context(self.d/'receipt',self.d/'row'),ser.source_authority(),patch.object(ser,'canonical',return_value=self.active):return config_lock.verify_live_config(config or SimpleNamespace(output_dir=self.output),self.row)
 def test_full_fake_pipeline(self):self.assertEqual(self.check()['status'],'MATCH_NOT_RELEASE')
 def test_untrusted_receipt(self):
  with patch.object(launch_authority,'MASTER_RELEASE_RECEIPT_SHA256','0'*64):
   with self.assertRaises(ValueError):self.check()
 def test_contract_mutation(self):
  (self.d/'contract').write_text('{}')
  with self.assertRaises(ValueError):self.check()
 def test_baseline_or_journal_mutation(self):
  (self.d/'journal').write_text('{}')
  with self.assertRaises(ValueError):self.check()
 def test_provider_or_source_mutation(self):
  self.c.write_text('mutated')
  with self.assertRaises(ValueError):self.check()
 def test_wrong_output_and_active(self):
  with self.assertRaises(ValueError):self.check(SimpleNamespace(output_dir=self.d/'wrong'))
  self.active['fields'][2][1]['x']=3
  with self.assertRaises(ValueError):self.check()
 def test_row_spoof(self):
  self.row['seed']=43
  with self.assertRaises(ValueError):self.check()
 def test_default_gate(self):
  with patch.object(auth,'EXECUTION_BLOCKED',True):
   with self.assertRaises(RuntimeError):self.check()
if __name__=='__main__':unittest.main()
