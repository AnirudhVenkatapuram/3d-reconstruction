"""Exact batch environment shared by production generation and Splat recovery."""
from pathlib import Path
import shlex

DEFAULT_PYTHON = '/home/qzf7nj/.conda/envs/ns2/bin/python'


def batch_environment(python=DEFAULT_PYTHON, threads=4):
    """Select native env executables even when user-site Python imports are disabled."""
    env_bin = str(Path(python).parent)
    probe = ("import json, pathlib, shutil, subprocess; "
             "actual=shutil.which('ninja'); "
             f"expected=pathlib.Path({str(Path(env_bin)/'ninja')!r}).resolve(); "
             "assert actual and pathlib.Path(actual).resolve()==expected, (actual,str(expected)); "
             "version=subprocess.check_output([actual,'--version'],text=True).strip(); "
             "print(json.dumps(dict(batch_ninja=actual,version=version)))")
    return ('set -euo pipefail\nmodule load gcc/11.4.0\nmodule load cuda/12.8.0\n'
            f'export PATH={shlex.quote(env_bin)}:"${{PATH}}"\n'
            f'export PYTHONNOUSERSITE=1\nexport OMP_NUM_THREADS={threads}\n'
            + shlex.join([python,'-c',probe])+'\n')
