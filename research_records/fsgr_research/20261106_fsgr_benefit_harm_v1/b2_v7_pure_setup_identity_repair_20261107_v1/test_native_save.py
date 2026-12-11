"""CPU synthetic execution of the unchanged native checkpoint saver."""
from pathlib import Path
import tempfile
import types
import unittest
from unittest.mock import patch
import checkpoint_policy
import layout
from nerfstudio.configs.experiment_config import ExperimentConfig

class NativeSave(unittest.TestCase):
    def trainer(self, path):
        obj=lambda:types.SimpleNamespace(state_dict=lambda:{'weight':1})
        return types.SimpleNamespace(step=29999,checkpoint_dir=path,
            config=types.SimpleNamespace(save_only_latest_checkpoint=True),
            pipeline=obj(),optimizers=types.SimpleNamespace(optimizers={},schedulers={}),grad_scaler=obj())
    def test_native_saver_latest_only_with_empty_directory(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d); target=root/'trainer'/'x'/'nerfstudio_models'; t=self.trainer(target)
            state=types.SimpleNamespace(capture_sidecar=lambda trainer:{'step':trainer.step})
            spec={'checkpoint_output_dir':str(target)}
            with patch.object(checkpoint_policy,'CHECKPOINT_IMPLEMENTATION_READY',True):
                receipt=checkpoint_policy.save(t,state,spec,root)
            self.assertEqual({p.name for p in target.iterdir()},{'step-000029999.ckpt','sidecar.pt'})
            self.assertEqual(len(receipt['checkpoint_sha256']),64)
    def test_preexisting_file_prevents_native_deletion(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d); target=root/'trainer'/'x'/'nerfstudio_models'; target.mkdir(parents=True)
            old=target/'step-000000999.ckpt'; old.write_bytes(b'old')
            with patch.object(checkpoint_policy,'CHECKPOINT_IMPLEMENTATION_READY',True), self.assertRaisesRegex(RuntimeError,'not empty'):
                checkpoint_policy.save(self.trainer(target),None,{'checkpoint_output_dir':str(target)},root)
            self.assertEqual(old.read_bytes(),b'old')
    def test_native_path_derivation_copy_does_not_mutate_config(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)/'task'; setup=root/'trainer'
            cfg=ExperimentConfig(_target=object,output_dir=setup,method_name='m',timestamp='t',experiment_name=None)
            cfg.pipeline.datamanager.data=Path(d)/'campus'
            cfg.save_only_latest_checkpoint=True
            spec={'output_dir':str(root),'setup_output_root':str(root),'setup_output_dir':str(setup),'checkpoint_output_dir':str(setup/'campus'/'m'/'t'/'nerfstudio_models')}
            self.assertEqual(layout.validate_config(cfg,spec),spec['checkpoint_output_dir'])
            self.assertIsNone(cfg.experiment_name)
            self.assertEqual(str(cfg.get_checkpoint_dir()),spec['checkpoint_output_dir'])
            self.assertEqual(cfg.experiment_name,'campus')

if __name__=='__main__':unittest.main()
