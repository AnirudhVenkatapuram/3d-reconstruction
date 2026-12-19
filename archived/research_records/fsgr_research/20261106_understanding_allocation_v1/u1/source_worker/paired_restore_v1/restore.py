"""Paired-prefix restore verifier for the deliberately paused worker only.

Uses caller-supplied trainer primitives; this is not a checkpoint loader or a
training entrypoint. Input artifacts must be trusted and frozen by the caller.
"""
import hashlib
import copy
import re
from pathlib import Path

_HEX=re.compile(r'^[0-9a-f]{64}$')
_KEYS={'pipeline','optimizers','schedulers','scaler','strategy','camera_queue','camera_sampler','train_cameras','rng'}
_FIRST={'rgb','camera','stem','photo_loss'}

def file_sha256(path):
    digest=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda:stream.read(1024*1024),b''): digest.update(chunk)
    return digest.hexdigest()

def make_verifier(meta, sidecar_path, *, load_sidecar, rebind, restore_sidecar, restore_rng, digests, first_forward):
    """Make a verifier matching paired_state interfaces plus a native-loss probe.

    `first_forward` returns digests for RGB, camera and photometric loss, and
    the exact training stem; it must not run an optimizer step. The runner must
    load meta['checkpoint'] before setup, then this function checks state digests.
    """
    meta=copy.deepcopy(meta)
    required={'checkpoint','checkpoint_sha256','sidecar_sha256','component_digests','first_forward'}
    if not isinstance(meta,dict) or not required.issubset(meta): raise ValueError('incomplete prefix metadata')
    for key in ('checkpoint_sha256','sidecar_sha256'):
        if not isinstance(meta[key],str) or not _HEX.fullmatch(meta[key]): raise ValueError('invalid hash')
    if set(meta['component_digests']) != _KEYS or any(not isinstance(v,str) or not _HEX.fullmatch(v) for v in meta['component_digests'].values()):
        raise ValueError('invalid complete component digests')
    if set(meta['first_forward']) != _FIRST or any(not isinstance(meta['first_forward'][k],str) or not meta['first_forward'][k] for k in _FIRST):
        raise ValueError('invalid first forward metadata')
    for key in ('rgb','camera','photo_loss'):
        if not _HEX.fullmatch(meta['first_forward'][key]): raise ValueError('invalid first forward digest')
    checkpoint=Path(meta['checkpoint']); sidecar_file=Path(sidecar_path)
    def verify_hashes():
        if file_sha256(checkpoint)!=meta['checkpoint_sha256'] or file_sha256(sidecar_file)!=meta['sidecar_sha256']:
            raise RuntimeError('prefix checkpoint or sidecar changed')
    def verify(trainer):
        verify_hashes()
        sidecar=load_sidecar(sidecar_file)
        verify_hashes()
        rebound=rebind(trainer)
        def restore():
            restore_sidecar(trainer,sidecar); restore_rng(sidecar['rng'])
        restore()
        if digests(trainer)!=meta['component_digests']: raise RuntimeError('restored complete state mismatch')
        try:
            first=first_forward(trainer)
            if first!=meta['first_forward']: raise RuntimeError('first RGB/camera/stem/photo loss mismatch')
        finally:
            restore()
        if digests(trainer)!=meta['component_digests']: raise RuntimeError('first-forward probe changed state')
        verify_hashes()
        return dict(checkpoint_sha256=meta['checkpoint_sha256'],sidecar_sha256=meta['sidecar_sha256'],
                    component_digests_verified=True,first_rgb_verified=True,first_photo_loss_verified=True,
                    camera_and_stem_verified=True,rebound_groups=rebound)
    return verify
