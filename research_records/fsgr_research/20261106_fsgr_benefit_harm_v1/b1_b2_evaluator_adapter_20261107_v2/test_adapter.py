import json,tempfile,unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import adapter,orchestrator as o
class Tests(unittest.TestCase):
    def test_default_entry_blocked(self):
        with self.assertRaisesRegex(RuntimeError,'hard block'):o.pipeline('/missing','', '/missing')
        with self.assertRaisesRegex(RuntimeError,'hard block'):o.worker('float','/missing','/missing','')
    def test_unresolved_metadata(self):
        with self.assertRaises(ValueError):adapter.validate_metadata({})
    def test_exclusive_fsynced_events(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'log'
            with p.open('x') as f:adapter.write_event(f,{'event':'FLOAT_ROW','id':'fake'})
            self.assertEqual(json.loads(p.read_text())['id'],'fake')
            with self.assertRaises(FileExistsError):p.open('x')
    def test_fake_two_process_failure_stops(self):
        with tempfile.TemporaryDirectory() as d:
            d=Path(d);spec={'files':{'release_receipt':{'path':'fake'}},'interpreters':{'float':{'path':o.FLOAT_PY},'dreamsim':{'path':o.DREAM_PY}},'sources':{}}
            p=d/'spec.json';p.write_text(json.dumps(spec)); calls=[]
            def fake_run(cmd,**kwargs):
                calls.append(cmd);return SimpleNamespace(returncode=1 if len(calls)==2 else 0)
            with patch.object(o,'BLOCKED',False),patch.object(adapter,'validate_metadata'),patch.object(adapter,'check_item'),patch.object(adapter,'sha',return_value='receipt'):
                with self.assertRaises(RuntimeError):o.pipeline(p,'receipt',d/'out',run=fake_run)
            self.assertEqual([x[0] for x in calls],[o.FLOAT_PY,o.DREAM_PY])
            rows=[json.loads(x) for x in (d/'out'/'orchestrator.jsonl').read_text().splitlines()]
            self.assertEqual(rows[-1]['status'],'ERROR')
    def test_bad_file_hash(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'fake';p.write_bytes(b'not an image')
            with self.assertRaises(ValueError):adapter.check_item({'path':str(p),'sha256':'0'*64})
if __name__=='__main__':unittest.main()
