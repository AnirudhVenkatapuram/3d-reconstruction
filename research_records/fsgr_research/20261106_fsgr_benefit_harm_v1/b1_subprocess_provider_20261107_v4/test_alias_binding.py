import sys
from pathlib import Path
import tempfile
import types
import unittest
from unittest.mock import patch
import teacher_attest
from test_hf_links import HuggingFaceLinks
from test_attestation import Teacher

class AliasBinding(unittest.TestCase):
    def test_canonical_snapshot_matches_exact_live_alias(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);teacher,args,snapshot,_=HuggingFaceLinks().make(root)
            alias=root/'live_alias';alias.symlink_to(snapshot,target_is_directory=True)
            authority={'status':'APPROVED_RESIDENT_TEACHER','schema':'VGGT_RESIDENT_ATTESTATION_V1','identity':'toy',
               'snapshot':{'config_path':args['config_path'],'config_sha256':args['config_sha'],'weights_path':args['weights_path'],'weights_sha256':args['weights_sha'],'snapshot_policy':'hf_relative_blobs','configured_alias':str(alias),'canonical_snapshot':str(snapshot)},'source_sha256':args['source_sha256']}
            spec={'teacher_attestation_identity':'toy','actual_teacher_configured_alias':str(alias)}
            module=types.ModuleType('vggt.models.vggt');module.VGGT=Teacher
            with patch.dict(sys.modules,{'vggt.models.vggt':module}):
                self.assertEqual(teacher_attest._bound(teacher,spec,authority)['tensor_count'],3)
                with self.assertRaisesRegex(RuntimeError,'alias differs'):teacher_attest._bound(teacher,dict(spec,actual_teacher_configured_alias=str(snapshot)),authority)
                alias.unlink();alias.symlink_to(root,target_is_directory=True)
                with self.assertRaisesRegex(RuntimeError,'does not resolve'):teacher_attest._bound(teacher,spec,authority)

if __name__=='__main__':unittest.main()
