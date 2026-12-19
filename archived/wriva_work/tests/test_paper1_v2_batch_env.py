"""Reproduce the production user-site/Ninja mismatch and verify environment selection."""
import importlib.util
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

SOURCE=Path(__file__).parents[1]/'scripts'/'paper1_v2_batch_env.py'
spec=importlib.util.spec_from_file_location('batch_env',SOURCE)
module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)


class BatchEnvironmentTest(unittest.TestCase):
    def test_excludes_broken_user_wrapper_and_uses_native_env_ninja(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);user=root/'user';native=root/'native';user.mkdir();native.mkdir()
            (user/'ninja').write_text('#!/bin/bash\n[[ "${PYTHONNOUSERSITE:-}" != 1 ]] || exit 73\necho user-wrapper\n')
            (native/'ninja').write_text('#!/bin/bash\necho 1.13.0\n')
            for p in (user/'ninja',native/'ninja'):p.chmod(0o755)
            (native/'python').symlink_to(sys.executable)
            env=dict(os.environ,PATH=f'{user}:/usr/bin:/bin',PYTHONNOUSERSITE='1')
            self.assertEqual(subprocess.run(['ninja','--version'],env=env,capture_output=True).returncode,73)
            script=module.batch_environment(str(native/'python'))
            # Module availability is site-owned; test the exact generated tool probe.
            script='\n'.join(line for line in script.splitlines() if not line.startswith('module load'))
            result=subprocess.run(['/bin/bash','-c',script],env=env,capture_output=True,text=True)
            self.assertEqual(result.returncode,0,result.stderr)
            self.assertIn(str(native/'ninja'),result.stdout)
            self.assertIn('1.13.0',result.stdout)

if __name__=='__main__':unittest.main()
