"""External bootstrap for a future B2 launcher; v1 cannot execute or release."""
import hashlib, importlib.util, json, sys
from pathlib import Path
import dependency_graph

LAUNCHER=Path(__file__).resolve().parent.parent/'b1_b2_pre_setup_lock_20261107_v2/master_launcher.py'
# After all upstream inputs freeze, a new bootstrap source must embed this SHA.
# An independent job manifest must pin that final bootstrap source as well.
TRUSTED_LAUNCHER_SHA256=None
EXECUTION_BLOCKED=True

def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def verify_launcher():
    if TRUSTED_LAUNCHER_SHA256 is None:raise RuntimeError('NOT RELEASED: no independently pinned launcher')
    if sha(LAUNCHER)!=TRUSTED_LAUNCHER_SHA256:raise ValueError('launcher hash mismatch')
    return TRUSTED_LAUNCHER_SHA256

def verify_graph(path,expected_sha256):
    # The trusted graph digest is part of a future independently pinned job manifest.
    if not isinstance(expected_sha256,str) or len(expected_sha256)!=64 or sha(path)!=expected_sha256:raise ValueError('graph digest mismatch')
    return dependency_graph.validate(json.loads(Path(path).read_text()))

def execute(*args,**kwargs):
    if EXECUTION_BLOCKED:raise RuntimeError('NOT RELEASED: B1 PASS and independent freeze required')
    raise RuntimeError('NOT RELEASED: execution path not implemented')

def main():raise SystemExit('NOT RELEASED: external bootstrap disabled')
if __name__=='__main__':main()
