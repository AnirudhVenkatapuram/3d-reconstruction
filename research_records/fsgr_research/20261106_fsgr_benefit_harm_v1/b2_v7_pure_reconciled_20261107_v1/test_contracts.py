import contextlib,copy,hashlib,json,tempfile,unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import canonical_config,config_lock
ROOT=Path(__file__).resolve().parent
class Tests(unittest.TestCase):
 def setUp(self):
  self.rows=json.loads((ROOT/'CONFIG_ROWS_DRAFT.json').read_text())['rows'];self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup);self.auth=Path(self.tmp.name)/'auth';self.auth.write_text(json.dumps({'status':'CONFIG_COMPARISON_AUTHORIZED','rows':self.rows}));self.authsha=hashlib.sha256(self.auth.read_bytes()).hexdigest()
 def check(self,scientific):
  entry=self.rows[scientific];contract=json.loads(Path(entry['contract_path']).read_text());events=[json.loads(x) for x in Path(contract['journal_path']).read_bytes().splitlines()];base=next(x['canonical'] for x in events if x.get('event')=='FULL_CONFIG' and x.get('status')=='PASS');active=copy.deepcopy(base)
  for f in active['fields']:
   if f[0] in contract['replacements']:f[1]=contract['replacements'][f[0]]['after']
  _,capture,stag,_,arm,*_=scientific.split('_');spec={'capture':capture,'seed':int(stag[1:]),'arm':arm,'task_id':scientific,'setup_output_dir':entry['setup_output_dir'],'config_authority_path':str(self.auth),'config_contract_path':entry['contract_path'],'source_and_input_sha256':{str(canonical_config.SPEC_PATH.resolve()):hashlib.sha256(canonical_config.SPEC_PATH.read_bytes()).hexdigest()}}
  with patch.object(config_lock,'AUTHORITY_SHA256',self.authsha),patch.object(canonical_config,'source_authority',return_value=contextlib.nullcontext()),patch.object(canonical_config,'canonical',return_value=active):return config_lock.verify_live_config(SimpleNamespace(output_dir=Path(entry['setup_output_dir'])),spec)
 def test_all_48_config_contracts(self):
  self.assertEqual(len(self.rows),48)
  for name in self.rows:self.assertEqual(self.check(name)['status'],'MATCH_NOT_RELEASE')
 def test_repeat_output_unique(self):
  outputs=[x['setup_output_dir'] for x in self.rows.values()];self.assertEqual(len(outputs),len(set(outputs)))
 def test_mutated_contract_hash_rejected(self):
  name=next(iter(self.rows));self.rows[name]['contract_sha256']='0'*64;self.auth.write_text(json.dumps({'status':'CONFIG_COMPARISON_AUTHORIZED','rows':self.rows}));self.authsha=hashlib.sha256(self.auth.read_bytes()).hexdigest()
  with self.assertRaises(ValueError):self.check(name)
if __name__=='__main__':unittest.main()
