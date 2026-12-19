from pathlib import Path
import inspect
import sys
import tempfile
import types
import unittest
from unittest.mock import patch
from safetensors.torch import save_file
import nerfstudio.utils.eval_utils as ev
import adapter
import attestation
import teacher_attest
from test_eval_hook import EvalTests, Config

class EvalBound(unittest.TestCase):
    def test_native_eval_with_bound_synthetic_safetensors(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);source,pipeline,checkpoint=EvalTests().fixture(root,True)
            config_file=root/'config.yml';config_file.write_text('synthetic')
            config=Config(root,pipeline,123)
            teacher=pipeline.teacher
            pipeline.model.config=types.SimpleNamespace(vggt_checkpoint=str(root/'live_alias'))
            repo=root/'models--toy--vggt';snapshot=repo/'snapshots'/('a'*40);snapshot.mkdir(parents=True)
            blobs=repo/'blobs';blobs.mkdir();(root/'live_alias').symlink_to(snapshot,target_is_directory=True)
            cfg_blob=blobs/('b'*40);cfg_blob.write_text('{}');weights_blob=blobs/('c'*64);save_file(teacher.state_dict(),str(weights_blob))
            config_path=snapshot/'config.json';config_path.symlink_to('../../blobs/'+cfg_blob.name)
            weights=snapshot/'model.safetensors';weights.symlink_to('../../blobs/'+weights_blob.name)
            source_path=str(Path(inspect.getsourcefile(type(teacher))).resolve())
            authority={'status':'APPROVED_RESIDENT_TEACHER','schema':'VGGT_RESIDENT_ATTESTATION_V1','identity':'toy',
                'snapshot':{'config_path':str(config_path),'config_sha256':attestation.sha(config_path),'weights_path':str(weights),'weights_sha256':attestation.sha(weights),'snapshot_policy':'hf_relative_blobs','configured_alias':str(root/'live_alias'),'canonical_snapshot':str(snapshot)},
                'source_sha256':{source_path:attestation.sha(source_path)}}
            spec={'arm':'C00','final_step':123,'teacher_attestation_identity':'toy','files':{'config':{'path':str(config_file)},'checkpoint':{'path':str(checkpoint),'sha256':attestation.sha(checkpoint)}}}
            module=types.ModuleType('vggt.models.vggt');module.VGGT=type(teacher)
            registered=types.SimpleNamespace(pipeline=types.SimpleNamespace(datamanager=types.SimpleNamespace(_target=object)))
            with patch.dict(sys.modules,{'vggt.models.vggt':module}),patch.object(teacher_attest,'verify',side_effect=lambda t,s:teacher_attest._bound(t,s,authority)),patch.object(ev,'TrainerConfig',Config),patch.object(ev.yaml,'load',return_value=config),patch.dict(ev.all_methods,{'dummy':registered}),patch.object(ev.torch.cuda,'is_available',return_value=False):
                _,restored,_,step=adapter._eval_setup_scoped(spec,ev.eval_setup,lambda c:c)
            self.assertEqual(step,123);self.assertTrue(all((a==b).all() for a,b in zip(source.pipeline.state_dict().values(),restored.state_dict().values())))

if __name__=='__main__':unittest.main()
