"""Scoped forked-RNG native initialization + ledger, not activated by driver."""
import contextlib,hashlib,json
from pathlib import Path
import torch

def hash_file(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()

@contextlib.contextmanager
def pinned_native_initialization(native_class,*,seed,expected_path,expected_sha256,on_receipt):
    if type(seed) is not int or not callable(on_receipt):raise ValueError('invalid seed/receipt sink')
    expected_path=Path(expected_path)
    if hash_file(expected_path)!=expected_sha256:raise RuntimeError('initialization reference hash mismatch')
    expected=json.loads(expected_path.read_text())
    if expected.get('mode')!='explicit_random' or expected.get('seed')!=seed or expected.get('seed_points_available') is not False:
        raise RuntimeError('initialization provenance differs')
    original=native_class.populate_modules
    def populate(self):
        with torch.random.fork_rng():
            torch.manual_seed(seed)
            original(self)
        arrays={k:v.detach().cpu().contiguous().numpy() for k,v in self.gauss_params.items()}
        if 'means' not in arrays:raise RuntimeError('missing initial Gaussian means')
        ledger=dict(mode='explicit_random',seed=seed,count=len(arrays['means']),random_scale=self.config.random_scale,
                    parameters_sha256={k:hashlib.sha256(v.tobytes()).hexdigest() for k,v in arrays.items()},
                    seed_points_available=self.seed_points is not None)
        if ledger!=expected:raise RuntimeError('initialization ledger mismatch')
        on_receipt(ledger)
    native_class.populate_modules=populate
    try:yield
    finally:native_class.populate_modules=original
