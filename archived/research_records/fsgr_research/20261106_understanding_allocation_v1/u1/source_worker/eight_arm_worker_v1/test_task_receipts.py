import hashlib,json,tempfile,unittest
from pathlib import Path
from task_receipts import claim,append_event,validate_lock

class Tests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.root=Path(self.tmp.name);self.out=self.root/'out';self.out.mkdir()
        a=self.root/'source';b=self.root/'input';a.write_bytes(b'source');b.write_bytes(b'input')
        sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
        self.lock={'sources':{str(a):sha(a)},'inputs':{str(b):sha(b)}};self.task='U2-t02-42-0-N'
    def tearDown(self):self.tmp.cleanup()
    def event(self,p,task,state,**kwargs):
        if kwargs.get('slurm_id') is not None:
            kwargs.setdefault('account','ml_at_uva');kwargs.setdefault('partition','gpu')
            if state=='COMPLETE_VALID':kwargs.setdefault('gpu_type','NVIDIA RTX A6000')
        return append_event(p,task,state,expected_owner_sha256=self.owner_sha,**kwargs)
    def test_claim_and_valid_append_only_lifecycle(self):
        p=claim(self.out,self.task,self.lock);self.owner_sha=hashlib.sha256((p/'OWNER.json').read_bytes()).hexdigest()
        with self.assertRaises(FileExistsError):claim(self.out,self.task,self.lock)
        for state,kw in [('READY',{}),('SUBMITTED',{'slurm_id':'123_0','accounting_state':'PENDING'}),('RUNNING',{'slurm_id':'123_0','accounting_state':'RUNNING'}),('COMPLETE_VALID',{'slurm_id':'123_0','accounting_state':'COMPLETED'})]:self.event(p,self.task,state,**kw)
        with self.assertRaises(RuntimeError):self.event(p,self.task,'RUNNING',slurm_id='123_0',accounting_state='RUNNING')
        self.assertEqual(len(list(p.glob('event_*.json'))),4)
    def test_changed_source_or_input_fails(self):
        p=claim(self.out,self.task,self.lock);self.owner_sha=hashlib.sha256((p/'OWNER.json').read_bytes()).hexdigest();Path(next(iter(self.lock['inputs']))).write_bytes(b'changed')
        with self.assertRaises(RuntimeError):self.event(p,self.task,'READY')
        self.assertFalse((p/'event_0000.json').exists())
    def test_reject_illegal_job_and_transition(self):
        p=claim(self.out,self.task,self.lock);self.owner_sha=hashlib.sha256((p/'OWNER.json').read_bytes()).hexdigest()
        with self.assertRaises(RuntimeError):self.event(p,self.task,'RUNNING',slurm_id='1',accounting_state='RUNNING')
        self.event(p,self.task,'READY')
        with self.assertRaises(ValueError):self.event(p,self.task,'SUBMITTED',slurm_id='1; rm',accounting_state='PENDING')
        self.event(p,self.task,'SUBMITTED',slurm_id='1',accounting_state='PENDING')
        with self.assertRaises(RuntimeError):self.event(p,self.task,'RUNNING',slurm_id='2',accounting_state='RUNNING')
    def test_wrong_gpu_and_account_are_rejected(self):
        p=claim(self.out,self.task,self.lock);self.owner_sha=hashlib.sha256((p/'OWNER.json').read_bytes()).hexdigest()
        self.event(p,self.task,'READY')
        with self.assertRaises(ValueError):self.event(p,self.task,'SUBMITTED',slurm_id='1',accounting_state='PENDING',account='other')
        self.event(p,self.task,'SUBMITTED',slurm_id='1',accounting_state='PENDING')
        with self.assertRaises(ValueError):self.event(p,self.task,'COMPLETE_VALID',slurm_id='1',accounting_state='COMPLETED',gpu_type='wrong GPU')
        with self.assertRaises(ValueError):self.event(p,self.task,'COMPLETE_VALID',slurm_id='1',accounting_state='FAILED')
    def test_receipt_corruption_and_wrong_id_fail(self):
        p=claim(self.out,self.task,self.lock);self.owner_sha=hashlib.sha256((p/'OWNER.json').read_bytes()).hexdigest();self.event(p,self.task,'READY')
        with self.assertRaises(RuntimeError):self.event(p,'U2-t02-42-1-N','READY')
        f=p/'event_0000.json';v=json.loads(f.read_text());v['seq']=3;f.write_text(json.dumps(v))
        with self.assertRaises(RuntimeError):self.event(p,self.task,'SUBMITTED',slurm_id='1',accounting_state='PENDING')
    def test_owner_tampering_rejected(self):
        p=claim(self.out,self.task,self.lock);self.owner_sha=hashlib.sha256((p/'OWNER.json').read_bytes()).hexdigest()
        (p/'OWNER.json').write_text('{}')
        with self.assertRaises(RuntimeError):self.event(p,self.task,'READY')
    def test_invalid_path_and_empty_lock_rejected(self):
        with self.assertRaises(ValueError):claim(self.out,'../unsafe',self.lock)
        with self.assertRaises(ValueError):validate_lock({'sources':{},'inputs':{}})
