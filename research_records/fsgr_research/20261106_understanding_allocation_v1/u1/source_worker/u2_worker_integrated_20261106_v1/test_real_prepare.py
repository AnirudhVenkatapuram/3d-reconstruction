"""Actual pinned configuration construction only; no Trainer.setup."""
import hashlib,os,unittest
from pathlib import Path
import torch
from campaign_worker import task_row
from integrated_driver import prepare,launch
from worker_skeleton import NotReleased

ROOT=Path(__file__).resolve().parent
class Tests(unittest.TestCase):
    def test_real_a_and_f_config_builds_still_paused(self):
        self.assertEqual(os.environ.get('CUDA_VISIBLE_DEVICES'),'');self.assertFalse(torch.cuda.is_available())
        pin=hashlib.sha256((ROOT/'SOURCE_PIN.json').read_bytes()).hexdigest()
        for arm in ('A','F'):
            c=prepare(task_row('t02',42,0,arm),snapshot_dir=ROOT,expected_manifest_sha=pin)
            self.assertIs(c.config._target,c.trainer_class);self.assertEqual(c.build_receipt['execution'],'HARD_BLOCKED')
            self.assertEqual(getattr(c.trainer_class.train_iteration,'__u2_guard__',None),'hard-stop-v1')
            self.assertEqual(c.config.pipeline.model.enable_perceptual_loss,arm=='F')
            if arm=='F':self.assertEqual(c.config.pipeline.model.perceptual_target_source,'matched_gt')
        with self.assertRaises(NotReleased):launch()
