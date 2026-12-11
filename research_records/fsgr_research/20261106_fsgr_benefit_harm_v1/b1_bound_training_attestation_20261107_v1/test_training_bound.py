from pathlib import Path
import tempfile
import types
import unittest
from unittest.mock import patch
import torch
from safetensors.torch import save_file
import runtime_binding
import teacher_attest
import attestation

class Teacher(torch.nn.Module):
    def __init__(self):super().__init__();self.linear=torch.nn.Linear(2,2)

class TestTrainingBinding(unittest.TestCase):
    def test_teacher_attested_once_before_return_and_rejected_on_mismatch(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);t=Teacher().eval().requires_grad_(False)
            config=root/'config.json';config.write_text('{}')
            weights=root/'model.safetensors';save_file(t.state_dict(),str(weights))
            authority={'status':'APPROVED_RESIDENT_TEACHER','schema':'VGGT_RESIDENT_ATTESTATION_V1','identity':'toy',
                'snapshot':{'config_path':str(config),'config_sha256':attestation.sha(config),'weights_path':str(weights),'weights_sha256':attestation.sha(weights)},
                'source_sha256':{str(Path(__file__).resolve()):attestation.sha(__file__)}}
            model=types.SimpleNamespace(config=types.SimpleNamespace(vggt_checkpoint=str(root)),_feature_cache=None,_vggt=t,
                _lookup_guide=lambda x:None,_maybe_load_vggt=lambda:t)
            trainer=types.SimpleNamespace(pipeline=types.SimpleNamespace(model=model))
            catalog={'scene':'toy','teacher_snapshot':str(root),'teacher_files':{}}
            attested=[]
            def verify(teacher,spec):
                attested.append(teacher)
                return attestation._attest(teacher,expected_class=Teacher,config_path=str(config),config_sha=attestation.sha(config),weights_path=str(weights),weights_sha=attestation.sha(weights),source_sha256=authority['source_sha256'])
            with patch.object(runtime_binding,'_preflight',return_value=([],{})),patch.object(teacher_attest,'verify',side_effect=verify):
                with runtime_binding._bound_training_inputs(trainer,catalog,expected_cache_class=None,expected_teacher_class=Teacher,teacher_spec={}):
                    self.assertIs(model._maybe_load_vggt(),t);self.assertIs(model._maybe_load_vggt(),t)
                self.assertEqual(attested,[t])
                with torch.no_grad():t.linear.weight.add_(1)
                with runtime_binding._bound_training_inputs(trainer,catalog,expected_cache_class=None,expected_teacher_class=Teacher,teacher_spec={}):
                    with self.assertRaisesRegex(RuntimeError,'tensor differs'):model._maybe_load_vggt()
    def test_public_entry_blocked(self):
        with self.assertRaisesRegex(RuntimeError,'NOT RELEASED'):runtime_binding.bound_training_inputs()

if __name__=='__main__':unittest.main()
