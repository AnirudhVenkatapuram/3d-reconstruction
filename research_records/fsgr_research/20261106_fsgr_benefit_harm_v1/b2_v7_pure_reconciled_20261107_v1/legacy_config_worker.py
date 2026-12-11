"""Isolated CPU constructor for trusted, source-pinned legacy configuration.

No Trainer.setup, model execution, CUDA or job submission. This process must
start before importing any unified B2 controls: legacy modules use unqualified
names and are isolated here rather than installed in the probe process.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import pickle
import sys

ROOT = Path(__file__).resolve().parent
LEGACY = ROOT.parent.parent / '20261106_understanding_allocation_v1/u1/source_worker/u2_integrated_guard_v18'
MANIFEST_SHA = '75bb0c10578ca92a133ccffb0763aa8adc9956739aaa84c8c7474cc8d0022b88'


def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--capture', choices=('t02', 't04'), required=True)
    parser.add_argument('--seed', choices=(42, 43), type=int, required=True)
    parser.add_argument('--arm', choices=('N', 'Z', 'C00', 'C10', 'C01', 'C11'), required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args()
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '': raise RuntimeError('CUDA must be explicitly hidden')
    if sha(LEGACY/'SOURCE_PIN.json') != MANIFEST_SHA: raise RuntimeError('legacy manifest identity differs')
    out = args.output_dir.resolve(strict=True)
    if any(out.iterdir()): raise RuntimeError('exclusive empty worker output directory required')
    sys.path.insert(0, str(LEGACY))
    import torch
    if torch.cuda.is_available(): raise RuntimeError('CUDA unexpectedly available')
    from campaign_worker import task_row
    from integrated_driver import prepare
    from nerfstudio.engine.trainer import Trainer
    legacy_arm = args.arm if args.arm in ('N', 'Z') else 'F'
    row = task_row(args.capture, args.seed, 0, legacy_arm)
    old = prepare(row, snapshot_dir=LEGACY, expected_manifest_sha=MANIFEST_SHA)
    if old.build_receipt.get('execution') != 'HARD_BLOCKED' or getattr(old.trainer_class.train_iteration, '__u2_guard__', None) != 'hard-stop-v1':
        raise RuntimeError('legacy constructor is not hard blocked')
    if old.config._target is not old.trainer_class: raise RuntimeError('legacy trainer target differs')
    # Remove the unpicklable legacy local trainer class; main provider installs a
    # new blocked diagnostic class after importing the pinned runtime source.
    old.config._target = Trainer
    payload = pickle.dumps(old.config, protocol=4)
    config_path = out/'config.pickle'
    with config_path.open('xb') as f:
        f.write(payload); f.flush(); os.fsync(f.fileno())
    result = {'status': 'CPU_CONFIG_ONLY_NO_TRAINING', 'capture': args.capture, 'seed': args.seed, 'arm': args.arm,
        'legacy_manifest_sha256': MANIFEST_SHA, 'row': row, 'build_receipt': old.build_receipt,
        'source_root': str((Path(row['source_plan']).parent/'source').resolve(strict=True)),
        'config_pickle_sha256': hashlib.sha256(payload).hexdigest(), 'trainer_setup': False, 'gpu_used': False}
    with (out/'result.json').open('x') as f:
        json.dump(result, f, sort_keys=True, indent=2); f.write('\n'); f.flush(); os.fsync(f.fileno())
    print(json.dumps({'status': result['status'], 'capture': args.capture, 'seed': args.seed, 'arm': args.arm}))


if __name__ == '__main__': main()
