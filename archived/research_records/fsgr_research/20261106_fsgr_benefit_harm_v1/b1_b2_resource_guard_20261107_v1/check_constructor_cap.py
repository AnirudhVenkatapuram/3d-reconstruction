"""Check one CPU-only B2 constructor; for batch use run under CPU Slurm."""
import argparse
import json
from pathlib import Path
import sys

root = Path(__file__).resolve().parent.parent / 'b1_b2_prepared_harness_20261107_v1'
sys.path.insert(0, str(root))
from prepare_b2 import prepare

parser = argparse.ArgumentParser()
parser.add_argument('--capture', choices=('t02', 't04'), required=True)
parser.add_argument('--seed', type=int, choices=(42, 43), required=True)
parser.add_argument('--arm', choices=('C00', 'C10', 'C01', 'C11'), required=True)
args = parser.parse_args()
config, _, _, receipt = prepare(args.capture, args.seed, args.arm)
value = getattr(config.pipeline.model, 'max_gaussians', None)
if value != 0:
    raise RuntimeError('constructed algorithmic count cap is not disabled')
print(json.dumps({'capture': args.capture, 'seed': args.seed, 'arm': args.arm,
                  'max_gaussians': value, 'trainer_setup': False,
                  'prefix_metadata_sha256': receipt['prefix_metadata_sha256']}, sort_keys=True))
