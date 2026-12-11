import copy
from pathlib import Path
import random
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
import torch
from nerfstudio.engine.trainer import Trainer
import synthetic_base as base
import teacher_restore as r

class Restore(unittest.TestCase):
    def fixture(self, root):
        torch.manual_seed(91)
        source=base.FakeTrainer(root)
        # optimizer, scheduler and scaler have nonempty state
        opt=source.optimizers.optimizers['fields']
        loss=source.pipeline.model.render(torch.ones(1,3)).sum()
        source.grad_scaler.scale(loss).backward(); source.grad_scaler.step(opt); source.grad_scaler.update()
        source.optimizers.schedulers['fields'].step()
        teacher=copy.deepcopy(source.pipeline.model._vggt)
        teacher.eval()
        Trainer.save_checkpoint(source,123)
        target=base.FakeTrainer(root,teacher=False)
        def initialize():
            random.random(); np.random.rand(); torch.rand(2)
            target.pipeline.model._vggt=copy.deepcopy(teacher)
            return target.pipeline.model._vggt
        target.pipeline.model._maybe_load_vggt=initialize
        return source,target,root/'step-000000123.ckpt'
    def test_actual_native_load_with_preinitialized_teacher(self):
        with tempfile.TemporaryDirectory() as d:
            source,target,path=self.fixture(Path(d)); before=r._rng(); bindings=r._bindings(target)
            receipt=r._restore_core(target,path,r.sha(path),Trainer._load_checkpoint,lambda t:None)
            self.assertEqual(receipt['teacher_keys'],2)
            self.assertTrue(r.equal(before,r._rng()))
            self.assertEqual(bindings,r._bindings(target))
            self.assertTrue(r.equal(source.pipeline.state_dict(),target.pipeline.state_dict()))
            self.assertTrue(r.equal(r._optimizer_state(source),r._optimizer_state(target)))
    def test_teacher_mismatch_and_hash_fail_before_native_load(self):
        with tempfile.TemporaryDirectory() as d:
            _,target,path=self.fixture(Path(d)); before=r._rng(); called=[]
            with self.assertRaisesRegex(RuntimeError,'hash mismatch'):r._restore_core(target,path,'0'*64,lambda t:called.append(1),lambda t:None)
            old=target.pipeline.model._maybe_load_vggt
            def altered():
                t=old()
                with torch.no_grad(): t.weight.add_(1)
                return t
            target.pipeline.model._maybe_load_vggt=altered
            with self.assertRaisesRegex(RuntimeError,'differs from pinned'):r._restore_core(target,path,r.sha(path),lambda t:called.append(1),lambda t:None)
            self.assertEqual(called,[]); self.assertTrue(r.equal(before,r._rng()))
    def test_public_entry_unconditionally_blocked(self):
        with self.assertRaisesRegex(RuntimeError,'NOT RELEASED'):r.restore()
        with patch.object(r,'RESTORE_IMPLEMENTATION_READY',True):
            with self.assertRaisesRegex(RuntimeError,'NOT RELEASED'):r.restore()

if __name__=='__main__':unittest.main()
