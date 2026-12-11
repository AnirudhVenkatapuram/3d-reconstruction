import json,os,tempfile,unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import matrix,row
class Tests(unittest.TestCase):
 def test_matrix_retains_failures_and_refuses_overwrite(self):
  with tempfile.TemporaryDirectory() as t, patch.object(matrix,'ROOT',Path(t)),patch.dict(os.environ,{'CUDA_VISIBLE_DEVICES':''}):
   calls=[]
   def fake(cmd,**kw):
    calls.append(cmd);Path(cmd[-1]).write_text(json.dumps({'event':'END','status':'PASS_DRAFT_ONLY'})+'\n');return SimpleNamespace(returncode=int(len(calls)==2))
   self.assertEqual(matrix.run('fake',fake),1);self.assertEqual(len(calls),24)
   records=[json.loads(x) for x in (Path(t)/'AUDIT_fake/events.jsonl').read_text().splitlines()];self.assertEqual(records[-1]['failures'],1)
   with self.assertRaises(FileExistsError):matrix.run('fake',fake)
 def test_cpu_guard(self):
  with patch.dict(os.environ,{'CUDA_VISIBLE_DEVICES':'0'}):
   with self.assertRaises(ValueError):matrix.run('fake')
 def test_reject_unexpected_configuration_change(self):
  from compare import compare
  p={'kind':'dataclass','class':'nerfstudio.engine.trainer.TrainerConfig','fields': [['_target',{'kind':'paused'}],['output_dir',{'kind':'path','value':'old'}],['other',1]]}
  import copy
  a=copy.deepcopy(p);a['fields'][0][1]={'kind':'active'};a['fields'][1][1]={'kind':'path','value':'new'}
  r={k:{'before':dict(p['fields'])[k],'after':dict(a['fields'])[k]} for k in ('_target','output_dir')};self.assertEqual(compare(p,a,r)['status'],'MATCH_NOT_RELEASE');a['fields'][2][1]=2
  with self.assertRaises(ValueError):compare(p,a,r)
if __name__=='__main__':unittest.main()
