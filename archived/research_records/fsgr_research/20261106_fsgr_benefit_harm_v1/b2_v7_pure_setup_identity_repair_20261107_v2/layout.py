"""Exact candidate layout; verify config-derived checkpoint before setup."""
from pathlib import Path
import copy

def _absolute(value):
    p = Path(value)
    if not p.is_absolute() or '..' in p.parts: raise RuntimeError('absolute non-traversing path required')
    # Reject existing symlinks in the path, including final component.
    for part in (p, *p.parents):
        if part.is_symlink(): raise RuntimeError('symlink in output path')
    return p

def validate(spec):
    root = _absolute(spec['output_dir'])
    setup_root = _absolute(spec['setup_output_root'])
    setup = _absolute(spec['setup_output_dir'])
    checkpoint = _absolute(spec['checkpoint_output_dir'])
    if setup_root != root or setup != root / 'trainer' or not checkpoint.is_relative_to(setup) or checkpoint == setup:
        raise RuntimeError('invalid B2 task layout')
    if checkpoint == root / 'receipt.json': raise RuntimeError('checkpoint collides with receipt')
    return root, setup, checkpoint

def validate_config(config, spec):
    _, setup, checkpoint = validate(spec)
    if Path(config.output_dir) != setup: raise RuntimeError('config setup output mismatch')
    computed = _absolute(copy.deepcopy(config).get_checkpoint_dir())
    if computed != checkpoint: raise RuntimeError('native config-derived checkpoint output mismatch')
    if config.save_only_latest_checkpoint is not True: raise RuntimeError('frozen latest-only checkpoint setting required')
    return str(computed)
