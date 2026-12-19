import hashlib,json,unittest
from pathlib import Path
import matrix
ROOT=Path(__file__).resolve().parent
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
class Tests(unittest.TestCase):
 def test_manifest_and_rows(self):
  p=ROOT/'AUDIT_INPUTS.json';self.assertEqual(sha(p),matrix.MANIFEST_SHA256);rows=json.loads(p.read_text());self.assertEqual(set(rows),set(matrix.TASKS));self.assertEqual(len(rows),24)
  for task,entry in rows.items():
   self.assertEqual(sha(entry['path']),entry['sha256']);s=json.loads(Path(entry['path']).read_text())
   self.assertEqual(f"{s['capture']}_s{s['seed']}_{s['arm']}",task);self.assertIs(s['audit_only'],True);self.assertEqual(s['release'],'NONE')
   self.assertEqual(s['output_dir'],str(ROOT/'RUN_INPUT'/task));self.assertEqual(s['legacy_constructor_output_dir'],str(ROOT/'RUN_INPUT'/task/'legacy_worker'))
 def test_manifest_cannot_authorize_training(self):
  for e in json.loads((ROOT/'AUDIT_INPUTS.json').read_text()).values():
   s=json.loads(Path(e['path']).read_text());self.assertNotIn('master_receipt_path',s);self.assertNotIn('config_contract_sha256',s)
if __name__=='__main__':unittest.main()
