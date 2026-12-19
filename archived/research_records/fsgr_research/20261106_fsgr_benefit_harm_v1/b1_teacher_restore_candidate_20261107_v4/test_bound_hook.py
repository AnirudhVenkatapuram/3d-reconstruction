import copy
import inspect
import sys
from pathlib import Path
import tempfile
import types
import unittest
from unittest.mock import patch
import torch
from safetensors.torch import save_file
from nerfstudio.engine.trainer import Trainer
import nerfstudio.engine.trainer as native
import diagnostic_identity as identity
import fake_provider
import teacher_restore as core
import teacher_attest
import attestation
import bound_hook
from test_setup_hook import NativeSetup

class BoundHook(unittest.TestCase):
    def test_teacher_attestation_integrated_with_native_setup(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d); source,trainer,path=NativeSetup().fixture(root,123,True)
            template=source.pipeline.model._vggt
            config=root/'config.json';config.write_text('{}')
            weights=root/'model.safetensors';save_file(template.state_dict(),str(weights))
            class_path=str(Path(inspect.getsourcefile(type(template))).resolve())
            authority={'status':'APPROVED_RESIDENT_TEACHER','schema':'VGGT_RESIDENT_ATTESTATION_V1','identity':'synthetic',
                       'snapshot':{'config_path':str(config),'config_sha256':attestation.sha(config),'weights_path':str(weights),'weights_sha256':attestation.sha(weights)},
                       'source_sha256':{class_path:attestation.sha(class_path)}}
            spec={'restore_mode':'teacher_checkpoint','checkpoint_path':str(path),'checkpoint_sha256':core.sha(path),'checkpoint_step':123,'teacher_attestation_identity':'synthetic'}
            module=types.ModuleType('vggt.models.vggt');module.VGGT=type(template)
            def verify(teacher,s):return teacher_attest._bound(teacher,s,authority)
            with patch.dict(sys.modules,{'vggt.models.vggt':module}),patch.object(teacher_attest,'verify',side_effect=verify),patch.object(identity,'PROVIDER',Path(fake_provider.__file__).resolve()),patch.object(identity,'PROVIDER_SHA',core.sha(fake_provider.__file__)),patch.object(native.writer,'setup_event_writer'),patch.object(native.writer,'setup_local_writer'),patch.object(native.writer,'put_config'),patch.object(native.profiler,'setup_profiler'),patch.object(native.dataclasses,'asdict',return_value={}):
                with bound_hook._bound_hook(trainer,spec) as receipt:Trainer.setup(trainer,test_mode='inference')
            self.assertEqual(receipt[0]['teacher_keys'],2)
            self.assertTrue(core.equal(source.pipeline.state_dict(),trainer.pipeline.state_dict()))
    def test_public_entry_blocked(self):
        with self.assertRaisesRegex(RuntimeError,'NOT RELEASED'):bound_hook.setup()

if __name__=='__main__':unittest.main()
