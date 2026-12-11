"""Blocked VGGT resident-state attestation; no real model setup or release."""
import hashlib
import inspect
from pathlib import Path
import random
import os
import re
import stat
import numpy as np
import torch
from safetensors import safe_open

ATTESTATION_READY=False

def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()

def rng_state():
    return (random.getstate(),np.random.get_state(),torch.get_rng_state(),
            torch.cuda.get_rng_state_all() if torch.cuda.is_initialized() else None)

def rng_equal(a,b):
    return (a[0]==b[0] and np.array_equal(a[1][1],b[1][1]) and a[1][0]==b[1][0] and a[1][2:]==b[1][2:]
            and torch.equal(a[2],b[2]) and ((a[3] is None and b[3] is None) or
            (a[3] is not None and b[3] is not None and len(a[3])==len(b[3]) and all(torch.equal(x,y) for x,y in zip(a[3],b[3])))))

def restore_rng(state):
    random.setstate(state[0]);np.random.set_state(state[1]);torch.set_rng_state(state[2])
    if state[3] is not None:torch.cuda.set_rng_state_all(state[3])

def verify_file(path,expected):
    path=Path(path)
    if not path.is_absolute() or not path.is_file() or any(p.is_symlink() for p in (path,*path.parents)):
        raise RuntimeError('source file must be absolute, regular and symlink-free')
    if not isinstance(expected,str) or len(expected)!=64 or sha(path)!=expected:raise RuntimeError('file digest mismatch')
    return path

def _identity(st):
    return (st.st_dev,st.st_ino,st.st_size,st.st_mtime_ns,st.st_ctime_ns,st.st_mode)

def _hf_snapshot(config_path,weights_path):
    config=Path(config_path); weights=Path(weights_path)
    if not config.is_absolute() or '..' in config.parts or '..' in weights.parts or config.name!='config.json' or weights.name!='model.safetensors' or config.parent!=weights.parent:
        raise RuntimeError('invalid snapshot layout')
    snap=config.parent
    if not re.fullmatch(r'(?:[0-9a-f]{40}|[0-9a-f]{64})',snap.name) or snap.parent.name!='snapshots':
        raise RuntimeError('snapshot revision/layout invalid')
    repo=snap.parent.parent; blobs=repo/'blobs'
    for p in (snap,snap.parent,repo,blobs,*repo.parents):
        if p.is_symlink():raise RuntimeError('symlink directory in snapshot path')
    evidence=[]; resolved=[]
    for path in (config,weights):
        link_before=os.lstat(path)
        if not stat.S_ISLNK(link_before.st_mode): raise RuntimeError('HF snapshot entry must be symlink')
        raw=os.readlink(path)
        if not re.fullmatch(r'\.\./\.\./blobs/[0-9a-f]{40}|\.\./\.\./blobs/[0-9a-f]{64}',raw):
            raise RuntimeError('snapshot symlink target is not an exact relative blob')
        blob=blobs/Path(raw).name
        if blob.is_symlink() or not blob.is_file() or blob.resolve(strict=True).parent!=blobs.resolve(strict=True):
            raise RuntimeError('invalid repository blob')
        stat_before=os.stat(blob,follow_symlinks=False)
        if not stat.S_ISREG(stat_before.st_mode):raise RuntimeError('blob is not regular')
        resolved.append(blob);evidence.append((path,raw,_identity(link_before),blob,_identity(stat_before)))
    def recheck():
        for path,raw,link_id,blob,blob_id in evidence:
            if os.readlink(path)!=raw or _identity(os.lstat(path))!=link_id or _identity(os.stat(blob,follow_symlinks=False))!=blob_id:
                raise RuntimeError('snapshot symlink/blob identity changed')
    return resolved[0],resolved[1],recheck

def _attest(teacher, *, expected_class, config_path, config_sha, weights_path, weights_sha, source_sha256, snapshot_policy="materialized"):
    """Private CPU-testable core; only a future independently authorized caller may use it."""
    before=rng_state()
    try:
        if snapshot_policy=='materialized':
            config=verify_file(config_path,config_sha);weights=verify_file(weights_path,weights_sha)
            if config.parent!=weights.parent or config.name!='config.json' or weights.name!='model.safetensors': raise RuntimeError('teacher snapshot layout mismatch')
            recheck=lambda:None
        elif snapshot_policy=='hf_relative_blobs':
            config,weights,recheck=_hf_snapshot(config_path,weights_path)
            if sha(config)!=config_sha or sha(weights)!=weights_sha:raise RuntimeError('blob digest mismatch')
            recheck()
        else: raise RuntimeError('unknown snapshot policy')
        if type(teacher) is not expected_class:raise RuntimeError('teacher class mismatch')
        source=inspect.getsourcefile(expected_class)
        if source is None or str(Path(source).resolve()) not in source_sha256:
            raise RuntimeError('teacher class source not pinned')
        if not source_sha256:raise RuntimeError('source lock missing')
        for source_path,digest in source_sha256.items(): verify_file(source_path,digest)
        if teacher.training or any(m.training for m in teacher.modules()):raise RuntimeError('teacher must be fully eval')
        if any(p.requires_grad for p in teacher.parameters()):raise RuntimeError('teacher must be frozen')
        resident=teacher.state_dict()
        if not resident:raise RuntimeError('empty resident teacher')
        with safe_open(str(weights),framework='pt',device='cpu') as stored:
            keys=set(stored.keys())
            if keys!=set(resident):raise RuntimeError('resident/safetensors keys differ')
            for key in sorted(keys):
                expected=stored.get_tensor(key); live=resident[key]
                if not isinstance(live,torch.Tensor) or live.is_meta or live.dtype!=expected.dtype or live.shape!=expected.shape:
                    raise RuntimeError('resident tensor dtype/shape mismatch: '+key)
                if not torch.equal(live.detach().cpu(),expected):raise RuntimeError('resident tensor differs: '+key)
        # Rehash both external inputs: detects but cannot prevent replacement races.
        if sha(config)!=config_sha or sha(weights)!=weights_sha:raise RuntimeError('snapshot bytes changed')
        recheck()
        if not rng_equal(before,rng_state()):raise RuntimeError('attestation changed RNG state')
        return {'status':'MATCHED_NEEDS_INDEPENDENT_AUTHORITY','tensor_count':len(resident),
                'weights_bytes':weights.stat().st_size,'weights_sha256':weights_sha,'config_sha256':config_sha}
    finally:
        restore_rng(before)

def attest(*args,**kwargs):
    if not ATTESTATION_READY:raise RuntimeError('NOT RELEASED: teacher attestation authority absent')
    raise RuntimeError('NOT RELEASED: no reviewed execution entry')
