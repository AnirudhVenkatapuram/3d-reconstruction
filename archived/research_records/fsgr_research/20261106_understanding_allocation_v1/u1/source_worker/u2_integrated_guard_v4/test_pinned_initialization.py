import hashlib,json,tempfile,unittest
from pathlib import Path
import torch
from pinned_initialization import pinned_native_initialization

class Native:
    def __init__(self):self.config=type('Cfg',(),{'random_scale':3.})() ;self.seed_points=None
    def populate_modules(self):self.gauss_params={'means':torch.randn(2,3),'opacities':torch.randn(2,1)}

def reference(seed):
    with torch.random.fork_rng():
        torch.manual_seed(seed);m=Native();m.populate_modules()
    return dict(mode='explicit_random',seed=seed,count=2,random_scale=3.,parameters_sha256={k:hashlib.sha256(v.numpy().tobytes()).hexdigest() for k,v in m.gauss_params.items()},seed_points_available=False)
class Tests(unittest.TestCase):
    def test_init_rng_isolated_and_ledger_equal(self):
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/'init.json';path.write_text(json.dumps(reference(42)));sha=hashlib.sha256(path.read_bytes()).hexdigest()
            before=torch.random.get_rng_state().clone();orig=Native.populate_modules;receipts=[]
            with pinned_native_initialization(Native,seed=42,expected_path=path,expected_sha256=sha,on_receipt=receipts.append):
                Native().populate_modules();Native().populate_modules()
            self.assertTrue(torch.equal(before,torch.random.get_rng_state()));self.assertIs(orig,Native.populate_modules)
            self.assertEqual(receipts,[reference(42),reference(42)])
    def test_bad_reference_and_bad_ledger_fail_closed(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'init.json';data=reference(42);p.write_text(json.dumps(data));sha=hashlib.sha256(p.read_bytes()).hexdigest()
            with self.assertRaises(RuntimeError):
                with pinned_native_initialization(Native,seed=42,expected_path=p,expected_sha256='0'*64,on_receipt=lambda x:None):pass
            data['count']=999;p.write_text(json.dumps(data));sha=hashlib.sha256(p.read_bytes()).hexdigest();orig=Native.populate_modules
            with self.assertRaises(RuntimeError):
                with pinned_native_initialization(Native,seed=42,expected_path=p,expected_sha256=sha,on_receipt=lambda x:None):Native().populate_modules()
            self.assertIs(orig,Native.populate_modules)
