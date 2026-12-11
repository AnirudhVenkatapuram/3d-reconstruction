import hashlib,json,tempfile,types,unittest
from pathlib import Path
from unittest.mock import patch
import correctness_release as cr
from worker_skeleton import NotReleased

class Tests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup);self.root=Path(self.tmp.name)
        self.c=types.SimpleNamespace(snapshot_sha='a'*64,row={'task_id':'U2-t02-42-0-F'});self.b=types.SimpleNamespace(start_step=1001,end_step=1100,event_step=1100)
        self.decision={'phase':'U1','decision':'PASS','issued_by':'master'}
        self.manifest={'phase':'U2','mode':'correctness','probes':[{'id':'p1','task_id':self.c.row['task_id'],'start_step':1001,'end_step':1100,'event_step':1100,'max_gpu_seconds':60}]}
        self.rebuild()
    def write(self,name,obj):
        p=self.root/name;raw=json.dumps(obj,sort_keys=True).encode();p.write_bytes(raw);return str(p),hashlib.sha256(raw).hexdigest()
    def rebuild(self):
        dp,dh=self.write('u1.json',self.decision);mp,mh=self.write('manifest.json',self.manifest)
        sp,sh=self.write('spec.json',{'phase':'U2','status':'FROZEN','mode':'correctness','manifest_sha256':mh,'source_manifest_sha256':self.c.snapshot_sha,'shared_preparation_max_gpu_seconds':10})
        rp,rh=self.write('release.json',{'phase':'U2','decision':'CORRECTNESS_RELEASE','issued_by':'master','u1_decision_sha256':dh,'spec_sha256':sh,'manifest_sha256':mh,'source_manifest_sha256':self.c.snapshot_sha})
        tp,_=self.write('trust.json',{'phase':'U2','issued_by':'master','u1_decision_path':dp,'u1_decision_sha256':dh,'spec_path':sp,'spec_sha256':sh,'manifest_path':mp,'manifest_sha256':mh,'release_path':rp,'release_sha256':rh,'source_manifest_sha256':self.c.snapshot_sha})
        self.trust=Path(tp)
    def validate(self):
        with patch.object(cr,'TRUST_PATH',self.trust):return cr.validate_binding(self.c,self.b)
    def test_valid_binding_authorizes_only_correctness(self):
        self.assertEqual(self.validate()['probe_id'],'p1')
        with patch.object(cr,'TRUST_PATH',self.trust):
            self.assertEqual(cr.authorize_correctness(release=None,candidate=self.c,bounds=self.b)['probe_id'],'p1')
            with self.assertRaises(NotReleased):cr.authorize_correctness(release={'fake':'release'},candidate=self.c,bounds=self.b)
    def test_missing_tampered_and_wrong_u1_rejected(self):
        for decision in ({'phase':'U1','decision':'GAP','issued_by':'master'},{'phase':'U1','decision':'PASS','issued_by':'impostor'}):
            self.decision=decision;self.rebuild()
            with self.assertRaises(NotReleased):self.validate()
        self.decision={'phase':'U1','decision':'PASS','issued_by':'master'};self.rebuild();(self.root/'spec.json').write_text('{}')
        with self.assertRaises(NotReleased):self.validate()
        self.trust.unlink()
        with self.assertRaises(NotReleased):self.validate()
    def test_mismatched_source_or_invalid_scope_rejected(self):
        self.c.snapshot_sha='b'*64
        with self.assertRaises(NotReleased):self.validate()
        self.c.snapshot_sha='a'*64
        for probes in ([dict(self.manifest['probes'][0],end_step=30000)],[dict(self.manifest['probes'][0],max_gpu_seconds=14401)],[dict(self.manifest['probes'][0],id=str(i)) for i in range(9)]):
            self.manifest['probes']=probes;self.rebuild()
            with self.assertRaises(NotReleased):self.validate()
if __name__=='__main__':unittest.main()
