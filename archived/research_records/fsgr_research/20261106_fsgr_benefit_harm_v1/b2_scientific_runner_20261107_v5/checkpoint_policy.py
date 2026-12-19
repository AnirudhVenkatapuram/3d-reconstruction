"""Candidate exact-target native full checkpoint; unconditionally blocked."""
from pathlib import Path
import os
import release_gate

CHECKPOINT_IMPLEMENTATION_READY = False

def preflight():
    if not CHECKPOINT_IMPLEMENTATION_READY: raise RuntimeError('BLOCKED: full checkpoint and sidecar output/restoration/parity and I/O budget not validated')
    raise RuntimeError('BLOCKED: checkpoint release and serialization proof unavailable')

def save(trainer, state, spec, output):
    """Native saver invoked only after exact target and clean output checks."""
    if not CHECKPOINT_IMPLEMENTATION_READY: raise RuntimeError('BLOCKED: checkpoint not approved')
    import torch
    from nerfstudio.engine.trainer import Trainer
    if trainer.step != 29999: raise RuntimeError('checkpoint step mismatch')
    target = Path(spec['checkpoint_output_dir']).resolve()
    if Path(trainer.checkpoint_dir).resolve() != target or not target.is_relative_to(Path(output).resolve()):
        raise RuntimeError('checkpoint output path mismatch')
    if target.exists() and any(target.iterdir()): raise RuntimeError('checkpoint output not empty')
    if trainer.config.save_only_latest_checkpoint is not True: raise RuntimeError('frozen latest-only checkpoint setting required')
    target.mkdir(parents=True, exist_ok=True)
    sidecar = state.capture_sidecar(trainer)
    Trainer.save_checkpoint(trainer, 29999)
    ckpt = target / 'step-000029999.ckpt'
    if not ckpt.is_file(): raise RuntimeError('native checkpoint missing')
    sidepath = target / 'sidecar.pt'
    with sidepath.open('xb') as f:
        torch.save(sidecar, f); f.flush(); os.fsync(f.fileno())
    return {'checkpoint_sha256':release_gate.sha256(ckpt), 'sidecar_sha256':release_gate.sha256(sidepath),
            'checkpoint':str(ckpt), 'sidecar':str(sidepath)}
