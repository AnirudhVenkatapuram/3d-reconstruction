"""Prospective acyclic independently pinned resident-teacher authority."""
import importlib
import json
from pathlib import Path
import attestation

AUTHORITY_SHA256=None

def _bound(teacher,spec,authority):
    if authority.get('status')!='APPROVED_RESIDENT_TEACHER': raise RuntimeError('teacher authority not approved')
    if authority.get('schema')!='VGGT_RESIDENT_ATTESTATION_V1': raise RuntimeError('teacher authority schema mismatch')
    snapshot=authority.get('snapshot')
    if not isinstance(snapshot,dict) or set(snapshot)!={'config_path','config_sha256','weights_path','weights_sha256','snapshot_policy','configured_alias','canonical_snapshot'}:
        raise RuntimeError('teacher snapshot authority incomplete')
    if spec.get('teacher_attestation_identity') != authority.get('identity') or not authority.get('identity'):
        raise RuntimeError('teacher identity differs from independent authority')
    alias=snapshot['configured_alias']; canonical=Path(snapshot['canonical_snapshot'])
    if spec.get('actual_teacher_configured_alias') != alias: raise RuntimeError('configured teacher alias differs from authority')
    if not canonical.is_absolute() or canonical.resolve(strict=True)!=canonical or Path(alias).resolve(strict=True)!=canonical:
        raise RuntimeError('configured teacher alias does not resolve to pinned canonical snapshot')
    if Path(snapshot['config_path'])!=canonical/'config.json' or Path(snapshot['weights_path'])!=canonical/'model.safetensors':
        raise RuntimeError('teacher entries differ from canonical snapshot')
    source=authority.get('source_sha256')
    if not isinstance(source,dict) or not source:raise RuntimeError('teacher source inventory missing')
    module=importlib.import_module('vggt.models.vggt')
    cls=getattr(module,'VGGT',None)
    if not isinstance(cls,type) or type(teacher) is not cls:raise RuntimeError('exact VGGT class required')
    result=attestation._attest(teacher,expected_class=cls,
        config_path=snapshot['config_path'],config_sha=snapshot['config_sha256'],
        weights_path=snapshot['weights_path'],weights_sha=snapshot['weights_sha256'],source_sha256=source,
        snapshot_policy=snapshot['snapshot_policy'])
    if Path(alias).resolve(strict=True)!=canonical:raise RuntimeError('teacher configured alias changed during attestation')
    return result

def verify(teacher,spec):
    if AUTHORITY_SHA256 is None: raise RuntimeError('NOT RELEASED: independent resident-teacher authority absent')
    # Never accept an authority merely because its hash appears in caller-provided spec.
    path=spec.get('teacher_attestation_authority_path')
    attestation.verify_file(path,AUTHORITY_SHA256)
    authority=json.loads(Path(path).read_text())
    return _bound(teacher,spec,authority)
