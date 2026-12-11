import os,unittest
from unittest.mock import patch
from worker_skeleton import NotReleased
import run_probe
class Tests(unittest.TestCase):
    def test_rejects_invalid_probe_and_non_slurm(self):
        with self.assertRaises(NotReleased):run_probe.run_probe('../x')
        with patch.dict(os.environ,{},clear=True):
            with self.assertRaises(NotReleased):run_probe.run_probe('U2-probe-01')
    def test_missing_release_never_constructs_trainer(self):
        with patch.dict(os.environ,{'SLURM_JOB_ID':'123','SLURM_JOB_ACCOUNT':'ml_at_uva','SLURM_JOB_PARTITION':'gpu'},clear=True):
            with patch.object(run_probe,'TRUST_PATH',__import__('pathlib').Path('/nonexistent/u1-trust')):
                with patch.object(run_probe,'prepare') as prepare:
                    with self.assertRaises(FileNotFoundError):run_probe.run_probe('U2-probe-01')
                    prepare.assert_not_called()
