"""Separately pinned launcher trust boundary; immutable v1 refuses real release."""
import contextlib,contextvars,hashlib,json
import launch_authority
from pathlib import Path

# Independent post-freeze launch/bootstrap pin required in a future version.
EXECUTION_BLOCKED=True
_CTX=contextvars.ContextVar('child_source_chain',default=None)
HERE=Path(__file__).resolve().parent
SERIALIZER=HERE/'canonical_config.py'
SOURCE_SPEC=HERE/'SOURCE_SPEC.json'
CORE_NAMES=('config_lock.py','compare.py','child_entry.py')

def sha(raw):return hashlib.sha256(raw).hexdigest()
def read(path):return Path(path).read_bytes()
def verify(receipt_path,row_path):
    if launch_authority.MASTER_RELEASE_RECEIPT_SHA256 is None:raise RuntimeError('NOT RELEASED: no independent receipt anchor')
    receipt_raw=read(receipt_path)
    if sha(receipt_raw)!=launch_authority.MASTER_RELEASE_RECEIPT_SHA256:raise ValueError('receipt hash')
    receipt=json.loads(receipt_raw);row_raw=read(row_path)
    if receipt.get('decision')!='PASS_B2_CORRECTNESS_RELEASE_FIXED_ARRAY' or receipt.get('spec_sha256')!=sha(row_raw):raise ValueError('release/row binding')
    row=json.loads(row_raw)
    if row.get('status')!='FROZEN_B2_SCIENTIFIC' or row.get('phase')!='B2':raise ValueError('row status')
    pins=row.get('source_and_input_sha256')
    if not isinstance(pins,dict):raise ValueError('missing source pins')
    # Launcher/receipt must be separately pinned, not referenced by row source hashes.
    if str(Path(__file__).resolve()) in pins or str(Path(receipt_path).resolve()) in pins or str(Path(row_path).resolve()) in pins:raise ValueError('circular authority pin')
    for path in (SERIALIZER,SOURCE_SPEC,*(HERE/name for name in CORE_NAMES)):
        if pins.get(str(path.resolve()))!=sha(read(path)):raise ValueError('unbound core: '+path.name)
    source_raw=read(SOURCE_SPEC);source=json.loads(source_raw)
    if source.get('status')!='SOURCE_IDENTITY_CANDIDATE_NOT_EXECUTION_RELEASE' or set(source.get('providers',{}))!={'C','NZ'}:raise ValueError('source spec schema')
    for entry in [*source['providers'].values(),source['trainer']]:
        p=Path(entry['path']).resolve(); actual=sha(read(p))
        if actual!=entry.get('sha256') or pins.get(str(p))!=actual:raise ValueError('row/source spec mismatch')
    return (receipt_raw,row_raw,source_raw,str(Path(receipt_path).resolve()),str(Path(row_path).resolve()))

@contextlib.contextmanager
def verified_child_context(receipt_path,row_path):
    # Tests may inject a fake anchor but production v1 is deliberately blocked.
    if EXECUTION_BLOCKED:raise RuntimeError('NOT RELEASED: child execution blocked')
    state=verify(receipt_path,row_path);token=_CTX.set(state)
    try:yield
    finally:_CTX.reset(token)

def require_verified_source_spec(path):
    state=_CTX.get()
    if state is None:raise RuntimeError('no independently verified child context')
    if Path(path).resolve()!=SOURCE_SPEC.resolve():raise ValueError('source spec path')
    fresh=verify(state[3],state[4])
    if fresh!=state:raise ValueError('authority state changed')
    return state[2]

def require_row_spec(spec):
    state=_CTX.get()
    if state is None:raise RuntimeError('no independently verified child context')
    fresh=verify(state[3],state[4])
    if fresh!=state or json.loads(state[1])!=spec:raise ValueError('row spec differs from verified bytes')
    return spec

def main():raise SystemExit('NOT RELEASED: no executable child launcher')
if __name__=='__main__':main()
