import hashlib,json,tempfile,unittest
from pathlib import Path
from setup_guard import record_probe_failure
class Tests(unittest.TestCase):
 def test_setup_failure_and_existing_marker(self):
  with tempfile.TemporaryDirectory() as d:
   p=Path(d)/'U2-t02-42-0-A';p.mkdir();owner=p/'OWNER.json';owner.write_text(json.dumps({'task_id':p.name}));h=hashlib.sha256(owner.read_bytes()).hexdigest()
   with self.assertRaisesRegex(ValueError,'setup'):
    with record_probe_failure(p,p.name,h,'123'):raise ValueError('setup')
   m=p/'CORRECTNESS_FAILURE.json';old=m.read_bytes();self.assertEqual(json.loads(old)['status'],'CORRECTNESS_FAILURE')
   with self.assertRaisesRegex(RuntimeError,'later'):
    with record_probe_failure(p,p.name,h,'123'):raise RuntimeError('later')
   self.assertEqual(m.read_bytes(),old)
 def test_bad_owner_refuses(self):
  with tempfile.TemporaryDirectory() as d:
   p=Path(d)/'U2-t02-42-0-A';p.mkdir();(p/'OWNER.json').write_text('{}')
   with self.assertRaises(RuntimeError):
    with record_probe_failure(p,p.name,'0'*64,'123'):pass
