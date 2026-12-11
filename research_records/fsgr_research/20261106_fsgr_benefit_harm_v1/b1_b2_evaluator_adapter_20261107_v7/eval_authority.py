"""Absent independent external pin blocks config and class identity checks."""
import hashlib
import importlib
import inspect
import json
from pathlib import Path
import eval_guard

AUTHORITY_SHA256=None

def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(1048576),b''):h.update(b)
    return h.hexdigest()

def _class(ref):
    if not isinstance(ref,dict) or set(ref)!={'module','qualname','source_path','source_sha256'}:raise RuntimeError('class lock incomplete')
    module=importlib.import_module(ref['module']);obj=module
    for part in ref['qualname'].split('.'):
        if part.startswith('_'):raise RuntimeError('private/local class reference forbidden')
        obj=getattr(obj,part)
    source=inspect.getsourcefile(obj)
    if not isinstance(obj,type) or source is None or str(Path(source).resolve())!=ref['source_path'] or sha(source)!=ref['source_sha256']:
        raise RuntimeError('class identity/source mismatch')
    return obj

def verify_config(config,spec):
    if AUTHORITY_SHA256 is None:raise RuntimeError('NOT RELEASED: eval guard authority absent')
    path=Path(spec['eval_guard_authority_path'])
    if not path.is_absolute() or sha(path)!=AUTHORITY_SHA256:raise RuntimeError('eval guard authority mismatch')
    authority=json.loads(path.read_text())
    if authority.get('status')!='APPROVED_EVAL_GUARD' or authority.get('identity')!=spec.get('eval_guard_identity'):
        raise RuntimeError('eval guard authority identity mismatch')
    parser=_class(authority['parser_class'])
    eval_guard.verify_setup_config(config,expected_parser_class=parser,expected_downscale=authority['downscale_factor'])
    return authority

def model_class(authority):return _class(authority['model_class'])
