import sys
from pathlib import Path
import tempfile
import types
import unittest
from unittest.mock import patch
import torch
from safetensors.torch import save_file
import teacher_attest as bound
import attestation

class SyntheticVGGT(torch.nn.Module):
    def __init__(self):super().__init__();self.encoder=torch.nn.Linear(2,2)

class Binding(unittest.TestCase):
    def fixture(self,root):
        model=SyntheticVGGT().eval().requires_grad_(False)
        config=root/'config.json';config.write_text('{}')
        weights=root/'model.safetensors';save_file(model.state_dict(),str(weights))
        authority={'status':'APPROVED_RESIDENT_TEACHER','schema':'VGGT_RESIDENT_ATTESTATION_V1','identity':'toy',
                   'snapshot':{'config_path':str(config),'config_sha256':attestation.sha(config),'weights_path':str(weights),'weights_sha256':attestation.sha(weights),'snapshot_policy':'materialized','configured_alias':str(root),'canonical_snapshot':str(root)},
                   'source_sha256':{str(Path(__file__).resolve()):attestation.sha(__file__)}}
        spec={'teacher_attestation_identity':'toy','actual_teacher_configured_alias':str(root)}
        module=types.ModuleType('vggt.models.vggt');module.VGGT=SyntheticVGGT
        return model,spec,authority,module
    def test_exact_teacher_bound_to_authority(self):
        with tempfile.TemporaryDirectory() as d:
            model,spec,auth,module=self.fixture(Path(d))
            with patch.dict(sys.modules,{'vggt.models.vggt':module}):
                self.assertEqual(bound._bound(model,spec,auth)['tensor_count'],2)
                with self.assertRaisesRegex(RuntimeError,'identity differs'):bound._bound(model,dict(spec,teacher_attestation_identity='other'),auth)
                with torch.no_grad():model.encoder.weight.add_(1)
                with self.assertRaisesRegex(RuntimeError,'tensor differs'):bound._bound(model,spec,auth)
    def test_public_attestation_not_caller_authorized(self):
        with self.assertRaisesRegex(RuntimeError,'independent resident-teacher authority absent'):bound.verify(None,{})

if __name__=='__main__':unittest.main()
