import contextlib
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch
import scientific_fit

class Cb:
    def __init__(self,t): self.t=t
    def run_callback_at_location(self, step, loc):
        if loc == 'before': self.t.pipeline.model.step=step

class Wiring(unittest.TestCase):
    def bundle(self):
        p=types.SimpleNamespace(model=types.SimpleNamespace(step=None),train=lambda:None)
        t=types.SimpleNamespace(pipeline=p,train_lock=contextlib.nullcontext())
        t.callbacks=[Cb(t)]
        receipt={'checkpoint_sha256':'a','sidecar_sha256':'b','component_digests_verified':True,'first_rgb_verified':True,'first_photo_loss_verified':True}
        return {'trainer':t,'state':object(),'before':'before','after':'after','prefix_verifier':lambda trainer:receipt}
    def test_each_arm_executes_order_and_saves(self):
        for arm in ('N','Z','C00','C10','C01','C11'):
            with self.subTest(arm=arm), tempfile.TemporaryDirectory() as d:
                b=self.bundle(); trace=[]
                @contextlib.contextmanager
                def native(a, abort, event):
                    trace.append(('enter_native',a)); yield; trace.append(('exit_native',a))
                @contextlib.contextmanager
                def feature(a, abort, event, restored):
                    trace.append(('enter_feature',a)); yield; trace.append(('exit_feature',a))
                def iteration(t,step):
                    self.assertEqual(t.step,step); self.assertEqual(t.pipeline.model.step,step)
                def save(t,state,spec,out):
                    self.assertEqual(t.step,29999); trace.append(('save',arm)); return {'done':True}
                spec={'arm':arm,'checkpoint_sha256':'a','sidecar_sha256':'b'}
                self.assertEqual(scientific_fit.execute(spec,b,native_iteration=iteration,checkpoint=save,output=d,native_scope=native,feature_scope=feature),{'done':True})
                kind='native' if arm in ('N','Z') else 'feature'
                self.assertEqual(trace,[('enter_'+kind,arm),('exit_'+kind,arm),('save',arm)])
                self.assertIn('completed_training_step',Path(d,'resource_events.jsonl').read_text())
    def test_bad_prefix_prevents_scope_and_save(self):
        b=self.bundle(); b['prefix_verifier']=lambda t:{}
        with tempfile.TemporaryDirectory() as d, self.assertRaises(RuntimeError):
            scientific_fit.execute({'arm':'N','checkpoint_sha256':'a','sidecar_sha256':'b'},b,native_iteration=None,checkpoint=None,output=d,native_scope=None,feature_scope=None)
    def test_failure_receipt(self):
        with tempfile.TemporaryDirectory() as d:
            out=Path(d,'task'); spec={'output_dir':str(out),'task_id':'x','arm':'N','source_and_input_sha256':{}}
            with patch.object(scientific_fit,'run',side_effect=RuntimeError('deliberate failure')):
                with self.assertRaises(RuntimeError): scientific_fit.recorded_run(spec,None,out)
            self.assertIn('deliberate failure',(out/'receipt.json').read_text())

if __name__=='__main__': unittest.main()
