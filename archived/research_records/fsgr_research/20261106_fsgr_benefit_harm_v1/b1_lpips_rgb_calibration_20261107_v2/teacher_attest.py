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
    if not isinstance(snapshot,dict) or set(snapshot)!={'config_path','config_sha256','weights_path','weights_sha256'}:
        raise RuntimeError('teacher snapshot authority incomplete')
    if spec.get('teacher_attestation_identity') != authority.get('identity') or not authority.get('identity'):
        raise RuntimeError('teacher identity differs from independent authority')
    source=authority.get('source_sha256')
    if not isinstance(source,dict) or not source:raise RuntimeError('teacher source inventory missing')
    module=importlib.import_module('vggt.models.vggt')
    cls=getattr(module,'VGGT',None)
    if not isinstance(cls,type) or type(teacher) is not cls:raise RuntimeError('exact VGGT class required')
    return attestation._attest(teacher,expected_class=cls,
        config_path=snapshot['config_path'],config_sha=snapshot['config_sha256'],
        weights_path=snapshot['weights_path'],weights_sha=snapshot['weights_sha256'],source_sha256=source)

def verify(teacher,spec):
    if AUTHORITY_SHA256 is None: raise RuntimeError('NOT RELEASED: independent resident-teacher authority absent')
    # Never accept an authority merely because its hash appears in caller-provided spec.
    path=spec.get('teacher_attestation_authority_path')
    attestation.verify_file(path,AUTHORITY_SHA256)
    authority=json.loads(Path(path).read_text())
    return _bound(teacher,spec,authority)
