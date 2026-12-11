from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import torch
from safetensors.torch import save_file
import attestation as a

class Teacher(torch.nn.Module):
    def __init__(self):
        super().__init__(); self.linear=torch.nn.Linear(2,3)
        self.register_buffer('running',torch.tensor([2.,4.]))
    def frozen(self):return self.eval().requires_grad_(False)

class Attestation(unittest.TestCase):
    def make(self,root):
        model=Teacher().frozen(); cfg=root/'config.json';cfg.write_text('{"synthetic":true}')
        weights=root/'model.safetensors';save_file(model.state_dict(),str(weights))
        args={'expected_class':Teacher,'config_path':str(cfg),'config_sha':a.sha(cfg),'weights_path':str(weights),'weights_sha':a.sha(weights),
              'source_sha256':{str(Path(__file__).resolve()):a.sha(__file__)}}
        return model,args
    def test_exact_tensors_keys_and_rng(self):
        with tempfile.TemporaryDirectory() as d:
            model,args=self.make(Path(d));state=a.rng_state();out=a._attest(model,**args)
            self.assertEqual(out['tensor_count'],3);self.assertEqual(out['weights_bytes'],Path(args['weights_path']).stat().st_size)
            self.assertTrue(a.rng_equal(state,a.rng_state()))
    def test_mutation_and_modes_refused(self):
        with tempfile.TemporaryDirectory() as d:
            model,args=self.make(Path(d))
            with torch.no_grad():model.linear.weight[0,0]+=1
            with self.assertRaisesRegex(RuntimeError,'tensor differs'):a._attest(model,**args)
            model,args=self.make(Path(d));model.train()
            with self.assertRaisesRegex(RuntimeError,'fully eval'):a._attest(model,**args)
            model,args=self.make(Path(d));model.linear.bias.requires_grad_(True)
            with self.assertRaisesRegex(RuntimeError,'frozen'):a._attest(model,**args)
    def test_bad_digest_missing_key_dtype_and_class(self):
        with tempfile.TemporaryDirectory() as d:
            model,args=self.make(Path(d));bad=dict(args,config_sha='0'*64)
            with self.assertRaisesRegex(RuntimeError,'digest mismatch'):a._attest(model,**bad)
            with self.assertRaisesRegex(RuntimeError,'class mismatch'):a._attest(model,**dict(args,expected_class=torch.nn.Module))
            model.register_buffer('extra',torch.ones(1))
            with self.assertRaisesRegex(RuntimeError,'keys differ'):a._attest(model,**args)
            model,args=self.make(Path(d));model.double()
            with self.assertRaisesRegex(RuntimeError,'dtype/shape mismatch'):a._attest(model,**args)
    def test_blocked_public_entry(self):
        with self.assertRaisesRegex(RuntimeError,'NOT RELEASED'):a.attest()
        with patch.object(a,'ATTESTATION_READY',True):
            with self.assertRaisesRegex(RuntimeError,'NOT RELEASED'):a.attest()

if __name__=='__main__':unittest.main()
