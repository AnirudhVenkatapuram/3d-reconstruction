from pathlib import Path
import os
import tempfile
import unittest
from unittest.mock import patch
import torch
from safetensors.torch import save_file
import attestation as a
from test_attestation import Teacher

class HuggingFaceLinks(unittest.TestCase):
    def make(self,root):
        repo=root/'models--fake--teacher';snap=repo/'snapshots'/('a'*40);blob=repo/'blobs';snap.mkdir(parents=True);blob.mkdir()
        config_blob=blob/('b'*40);config_blob.write_text('{}')
        model=Teacher().frozen();weights_blob=blob/('c'*64);save_file(model.state_dict(),str(weights_blob))
        (snap/'config.json').symlink_to('../../blobs/'+config_blob.name)
        (snap/'model.safetensors').symlink_to('../../blobs/'+weights_blob.name)
        args={'expected_class':Teacher,'config_path':str(snap/'config.json'),'config_sha':a.sha(config_blob),
              'weights_path':str(snap/'model.safetensors'),'weights_sha':a.sha(weights_blob),
              'source_sha256':{str(Path(__import__('test_attestation').__file__).resolve()):a.sha(__import__('test_attestation').__file__)},
              'snapshot_policy':'hf_relative_blobs'}
        return model,args,snap,blob
    def test_exact_relative_snapshot_and_rng(self):
        with tempfile.TemporaryDirectory() as d:
            model,args,_,_=self.make(Path(d));rng=a.rng_state()
            self.assertEqual(a._attest(model,**args)['tensor_count'],3);self.assertTrue(a.rng_equal(rng,a.rng_state()))
    def test_arbitrary_symlink_and_bad_hash_refused(self):
        with tempfile.TemporaryDirectory() as d:
            model,args,snap,blob=self.make(Path(d));p=snap/'model.safetensors';p.unlink();p.symlink_to(str(blob/('c'*64)))
            with self.assertRaisesRegex(RuntimeError,'exact relative blob'):a._attest(model,**args)
        with tempfile.TemporaryDirectory() as d:
            model,args,_,_=self.make(Path(d));args['weights_sha']='0'*64
            with self.assertRaisesRegex(RuntimeError,'blob digest mismatch'):a._attest(model,**args)
    def test_blob_symlink_or_changed_identity_refused(self):
        with tempfile.TemporaryDirectory() as d:
            model,args,snap,blob=self.make(Path(d));p=blob/('c'*64);p.unlink();p.symlink_to('/tmp/not-a-blob')
            with self.assertRaisesRegex(RuntimeError,'invalid repository blob'):a._attest(model,**args)
        with tempfile.TemporaryDirectory() as d:
            model,args,snap,blob=self.make(Path(d));_,_,recheck=a._hf_snapshot(args['config_path'],args['weights_path'])
            p=snap/'config.json';target=os.readlink(p);p.unlink();p.symlink_to(target)
            with self.assertRaisesRegex(RuntimeError,'identity changed'):recheck()
    def test_mismatch_and_public_release_refused(self):
        with tempfile.TemporaryDirectory() as d:
            model,args,_,_=self.make(Path(d));
            with torch.no_grad(): model.linear.bias.add_(1)
            with self.assertRaisesRegex(RuntimeError,'tensor differs'):a._attest(model,**args)
        with self.assertRaisesRegex(RuntimeError,'NOT RELEASED'):a.attest()

if __name__=='__main__':unittest.main()
