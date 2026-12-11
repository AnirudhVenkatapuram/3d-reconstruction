"""Prospective pre-load adapter; execution disabled independent of flags."""
from contextlib import contextmanager
import setup_hook
import teacher_attest

@contextmanager
def _bound_hook(trainer, spec):
    mode=spec['restore_mode']
    if mode not in ('training_prefix','teacher_checkpoint'): raise RuntimeError('unknown restore mode')
    def attest(teacher): return teacher_attest.verify(teacher,spec)
    with setup_hook._hook(trainer,spec['checkpoint_path'],spec['checkpoint_sha256'],spec['checkpoint_step'],mode,attest) as receipt:
        yield receipt

def setup(*args,**kwargs):
    raise RuntimeError('NOT RELEASED: bound setup has no approved entry')
