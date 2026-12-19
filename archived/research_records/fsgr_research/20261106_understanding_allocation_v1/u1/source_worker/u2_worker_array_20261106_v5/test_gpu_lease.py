import hashlib,json,tempfile,unittest
from pathlib import Path
from gpu_lease import CooperativeLease,live_recheck

class Tests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.root=Path(self.tmp.name);self.p=self.root/'registry.json';self.p.write_text(json.dumps({'schema':1,'project':'understanding_allocation','job_ids':['123','456']}));self.hash=hashlib.sha256(self.p.read_bytes()).hexdigest()
    def tearDown(self):self.tmp.cleanup()
    def runner(self,q='',a='123|COMPLETED\n456|FAILED\n'):
        return lambda argv: q if argv[0]=='squeue' else a
    def test_accounting_queries_canonical_jobid(self):
        commands=[]
        def runner(argv):
            commands.append(argv)
            return '' if argv[0]=='squeue' else '123_0|COMPLETED\n456|FAILED\n'
        live_recheck(self.p,self.hash,user='test',runner=runner)
        self.assertIn('--format=JobID,State',commands[1])
    def test_acquire_and_release_atomic(self):
        a=CooperativeLease(self.root,self.p,self.hash,user='test',runner=self.runner());self.assertEqual(a.acquire()['central_running'],0)
        b=CooperativeLease(self.root,self.p,self.hash,user='test',runner=self.runner())
        with self.assertRaises(FileExistsError):b.acquire()
        a.release();self.assertFalse(a.lock.exists())
    def test_own_array_throttle_and_foreign_project(self):
        r=self.runner('123_0|RUNNING\n123_1|RUNNING\n123_2|PENDING\n','456|COMPLETED\n')
        self.assertEqual(live_recheck(self.p,self.hash,user='test',allow_array='123',runner=r)['central_running'],2)
        with self.assertRaises(RuntimeError):live_recheck(self.p,self.hash,user='test',allow_array='123',runner=self.runner('123_0|RUNNING\n123_1|RUNNING\n123_2|RUNNING\n','456|COMPLETED\n'))
        with self.assertRaises(RuntimeError):live_recheck(self.p,self.hash,user='test',allow_array='123',runner=self.runner('456|PENDING\n','456|PENDING\n'))
        with self.assertRaises(RuntimeError):live_recheck(self.p,self.hash,user='test',allow_array='123',runner=self.runner('123|RUNNING\n','456|COMPLETED\n'))
    def test_missing_accounting_and_changed_registry_fail(self):
        with self.assertRaises(RuntimeError):live_recheck(self.p,self.hash,user='test',runner=self.runner('', '123|COMPLETED\n'))
        self.p.write_text('{}')
        with self.assertRaises(RuntimeError):live_recheck(self.p,self.hash,user='test',runner=self.runner())
    def test_append_only_registry_revision(self):
        a=CooperativeLease(self.root,self.p,self.hash,user='test',runner=self.runner());a.acquire()
        revision=self.root/'registry_v2.json';r=a.register_array('789',revision)
        self.assertEqual(json.loads(self.p.read_text())['job_ids'],['123','456'])
        self.assertEqual(json.loads(revision.read_text())['job_ids'],['123','456','789'])
        self.assertEqual(r['registry_sha256'],a.registry_sha)
        a.runner=self.runner('', '123|COMPLETED\n456|FAILED\n789|COMPLETED\n');a.release()
    def test_registry_revision_refuses_overwrite(self):
        a=CooperativeLease(self.root,self.p,self.hash,user='test',runner=self.runner());a.acquire()
        with self.assertRaises(FileExistsError):a.register_array('789',self.p)
    def test_failed_acquisition_preserves_lock_and_no_forced_unlock(self):
        a=CooperativeLease(self.root,self.p,self.hash,user='test',runner=self.runner('123|RUNNING\n'))
        with self.assertRaises(RuntimeError):a.acquire()
        self.assertTrue(a.lock.exists())
        with self.assertRaises(RuntimeError):a.release()
    def test_scheduler_failure_fails_closed(self):
        def fail(args):raise RuntimeError('scheduler unavailable')
        with self.assertRaises(RuntimeError):live_recheck(self.p,self.hash,user='test',runner=fail)
