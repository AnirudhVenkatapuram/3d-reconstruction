import json,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
import verify_join as v
class Tests(unittest.TestCase):
 def test_all_journals_and_reconstruction(self):
  receipt=v.audit();self.assertEqual(len(receipt['tasks']),24);self.assertEqual(sum(x['job']=='22623410' for x in receipt['tasks'].values()),8)
 def test_tampered_join_fails(self):
  data=json.loads(v.JOIN.read_bytes());data['tasks']['t02_s42_C00']['sha256']='0'*64
  with tempfile.TemporaryDirectory() as d:
   p=Path(d)/'join.json';p.write_text(json.dumps(data))
   with patch.object(v,'JOIN',p):
    with self.assertRaises(ValueError):v.audit()
 def test_wrong_expected_source_fails(self):
  with patch.dict(v.PROVIDERS,{'C':'0'*64}):
   with self.assertRaises(ValueError):v.audit()
if __name__=='__main__':unittest.main()
