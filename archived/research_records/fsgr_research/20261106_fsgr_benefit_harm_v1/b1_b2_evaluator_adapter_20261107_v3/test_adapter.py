import json,tempfile,unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import adapter,orchestrator as o
class Tests(unittest.TestCase):
    def test_default_entry_blocked(self):
        with self.assertRaisesRegex(RuntimeError,'hard block'):o.pipeline('/missing','', '/missing')
        with self.assertRaisesRegex(RuntimeError,'hard block'):o.worker('float','/missing','/missing','','')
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
            d=Path(d);spec={'files':{'release_receipt':{'path':'fake'}},'interpreters':{'float':{'path':o.FLOAT_PY},'dreamsim':{'path':o.DREAM_PY}},'sources':{},'worker_timeout_seconds':60}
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
    def test_bound_journal(self):
        with tempfile.TemporaryDirectory() as t:
            d=Path(t); g=d/'gt';p=d/'pred';g.write_bytes(b'fake gt');p.write_bytes(b'fake pred')
            item=lambda x:{'path':str(x),'sha256':adapter.sha(x)}
            r=[{'event':'START','stage':'float'},{'event':'FLOAT_VIEW_START','id':'a'},{'event':'FLOAT_ROW','row':{'id':'a','gt':item(g),'pred':item(p)}},{'event':'END','status':'PASS'}]
            f=d/'float.jsonl';f.write_text(''.join(json.dumps(x)+'\n' for x in r));h=adapter.sha(f)
            self.assertEqual(o.verify_float_journal(f,h,[{'id':'a'}],d)[0]['id'],'a')
            p.write_bytes(b'changed')
            with self.assertRaises(ValueError):o.verify_float_journal(f,h,[{'id':'a'}],d)
            with self.assertRaises(ValueError):o.verify_float_journal(f,'0'*64,[{'id':'a'}],d)
    def test_timeout_preserved(self):
        import subprocess
        with tempfile.TemporaryDirectory() as t:
            d=Path(t);spec={'files':{'release_receipt':{'path':'fake'}},'interpreters':{'float':{'path':o.FLOAT_PY},'dreamsim':{'path':o.DREAM_PY}},'sources':{},'worker_timeout_seconds':1}
            p=d/'spec';p.write_text(json.dumps(spec))
            def timeout(*args,**kwargs):raise subprocess.TimeoutExpired('fake',1)
            with patch.object(o,'BLOCKED',False),patch.object(adapter,'validate_metadata'),patch.object(adapter,'check_item'),patch.object(adapter,'sha',return_value='receipt'):
                with self.assertRaises(subprocess.TimeoutExpired):o.pipeline(p,'receipt',d/'out',run=timeout)
            rows=[json.loads(x) for x in (d/'out'/'orchestrator.jsonl').read_text().splitlines()];self.assertEqual(rows[-1]['type'],'TimeoutExpired')
    def test_offline_environment(self):
        self.assertEqual(o.offline_env()['HF_HUB_OFFLINE'],'1')
if __name__=='__main__':unittest.main()
