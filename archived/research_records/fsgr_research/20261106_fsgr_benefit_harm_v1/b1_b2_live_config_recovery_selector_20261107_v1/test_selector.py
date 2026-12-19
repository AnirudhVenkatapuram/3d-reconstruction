import copy,json,unittest
from select_failures import TASKS,select
class Tests(unittest.TestCase):
 def fixture(self):
  e=[];j={}
  for i,t in enumerate(sorted(TASKS)):
   success=i>=4;e.extend([{'event':'START','task':t},{'event':'END_ROW','task':t,'returncode':0 if success else 1,'journal_complete':success}]);j[t]=json.dumps({'event':'END','status':'PASS_AUDIT_NOT_RELEASE' if success else 'ERROR'}).encode()+b'\n'
  e.append({'event':'END','rows':24,'failures':4,'status':'DRAFT_ONLY'});return e,j
 def test_failed_only(self):
  e,j=self.fixture();x=select(e,j,'FAILED','1:0');self.assertEqual(x['failures'],sorted(TASKS)[:4]);self.assertEqual(len(x['all_rows']),24)
 def test_running_and_partial(self):
  e,j=self.fixture()
  with self.assertRaises(ValueError):select(e,j,'RUNNING','0:0')
  with self.assertRaises(ValueError):select(e[:-1],j,'FAILED','1:0')
 def test_bad_journal_and_aggregate(self):
  e,j=self.fixture();t=sorted(TASKS)[-1];j[t]=b'bad\n'
  with self.assertRaises(ValueError):select(e,j,'FAILED','1:0')
 def test_mismatch_and_duplicate(self):
  e,j=self.fixture();e[1]['task']='wrong'
  with self.assertRaises(ValueError):select(e,j,'FAILED','1:0')
 def test_recovery_spec_rewrite(self):
  from prepare_recovery import rewrite_spec
  from pathlib import Path
  source=Path('/source');dest=Path('/dest');spec={'source_and_input_sha256':{'/source/worker_guard.py':'abc'},'audit_only':True,'release':'NONE'}
  result=rewrite_spec(spec,'t02_s42_N',source,dest,'abc')
  self.assertEqual(result['source_and_input_sha256'],{'/dest/worker_guard.py':'abc'});self.assertEqual(result['output_dir'],'/dest/RUN_INPUT/t02_s42_N')
  with self.assertRaises(ValueError):rewrite_spec(spec,'t02_s42_N',source,dest,'wrong')
if __name__=='__main__':unittest.main()
