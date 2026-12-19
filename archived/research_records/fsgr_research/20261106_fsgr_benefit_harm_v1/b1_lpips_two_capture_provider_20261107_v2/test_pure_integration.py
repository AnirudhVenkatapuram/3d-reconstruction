import hashlib
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch
from nerfstudio.engine.trainer import Trainer
import provider_c
import canonical_config
import setup_hook
import two_capture

class PureIntegration(unittest.TestCase):
    def test_source_pinned_pure_factory_class_matches_hook(self):
        config=SimpleNamespace(_target=Trainer,output_dir=None)
        built=provider_c.build_config(config,Path('/tmp/calibration_candidate'))
        cls=built._target;self.assertEqual(cls.__qualname__,'build_config.<locals>.B2DiagnosticTrainer')
        digest=hashlib.sha256(canonical_config.SPEC_PATH.read_bytes()).hexdigest()
        with canonical_config.source_authority(digest):
            descriptor=canonical_config.diagnostic_target_descriptor(cls,'C')
        self.assertEqual(descriptor['factory_source_path'],str(Path(provider_c.__file__).resolve()))
        trainer=cls.__new__(cls)
        with patch.object(setup_hook,'SOURCE_IDENTITY_SHA256',digest):
            with self.assertRaisesRegex(RuntimeError,'invalid checkpoint mode'):
                with setup_hook._hook(trainer,'none','none',0,'bad',lambda t:None):pass
        with self.assertRaisesRegex(RuntimeError,'source authority absent'):
            with setup_hook._hook(trainer,'none','none',0,'bad',lambda t:None):pass
    def test_changed_spec_hash_and_release_refuse(self):
        with self.assertRaises(ValueError):
            with canonical_config.source_authority('0'*64):pass
        with self.assertRaisesRegex(RuntimeError,'NOT RELEASED'):provider_c.build({})
        with self.assertRaisesRegex(RuntimeError,'NOT RELEASED'):two_capture.collect()

if __name__=='__main__':unittest.main()
