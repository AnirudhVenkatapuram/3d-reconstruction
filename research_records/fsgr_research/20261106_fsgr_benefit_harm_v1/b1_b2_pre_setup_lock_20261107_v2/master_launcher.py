"""Prospective acyclic authority verifier; permanently disabled in this version."""
import contextlib,contextvars,hashlib,json
from pathlib import Path

# To release, independent master creates a new launcher AFTER freezing authority.
# The authority pins provider/core files but MUST NOT pin this launcher or bundle lock.
# An independently pinned external bootstrap must verify this launcher's own hash.
TRUSTED_AUTHORITY_SHA256=None
_VERIFIED=contextvars.ContextVar('verified_authority',default=None)
HERE=Path(__file__).resolve().parent
REQUIRED={'provider.py','provider_nz.py','config_lock.py','canonical_config.py','compare.py'}
def digest(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def verify_inputs(authority_path,spec):
    if TRUSTED_AUTHORITY_SHA256 is None:raise RuntimeError('NOT RELEASED: no launcher trust anchor')
    if digest(authority_path)!=TRUSTED_AUTHORITY_SHA256:raise ValueError('untrusted authority')
    authority=json.loads(Path(authority_path).read_text())
    if authority.get('status')!='CONFIG_COMPARISON_AUTHORIZED':raise ValueError('authority status')
    files=authority.get('sources')
    if not isinstance(files,dict) or set(files)!=REQUIRED:raise ValueError('core source family')
    for name in REQUIRED:
        if digest(HERE/name)!=files[name]:raise ValueError('core source mismatch: '+name)
    if spec.get('config_authority_path')!=str(Path(authority_path)):raise ValueError('authority path mismatch')
    task=f"{spec['capture']}_s{spec['seed']}_{spec['arm']}"
    expected=authority.get('rows',{}).get(task,{}).get('spec_sha256')
    actual=hashlib.sha256(json.dumps(spec,sort_keys=True,separators=(',',':'),ensure_ascii=True,allow_nan=False).encode('ascii')).hexdigest()
    if expected!=actual:raise ValueError('untrusted row spec')
    return authority
@contextlib.contextmanager
def trusted_session(authority_path,spec):
    authority=verify_inputs(authority_path,spec)
    token=_VERIFIED.set((authority,id(spec),digest(authority_path)))
    try:yield
    finally:_VERIFIED.reset(token)
def require_verified_authority(spec):
    state=_VERIFIED.get()
    if state is None or state[1]!=id(spec) or state[2]!=TRUSTED_AUTHORITY_SHA256:raise RuntimeError('no verified master launch context')
    # Detect mutation of authority file/core files since the initial check.
    authority=verify_inputs(spec['config_authority_path'],spec)
    if authority!=state[0]:raise ValueError('authority changed')
    return authority

def main():
    raise SystemExit('NOT RELEASED: no executable launch in this version')
if __name__=='__main__':main()
