"""CPU metadata check of the actual frozen FeatureCache class/index only."""
import argparse
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace
from catalog import sha
from runtime_binding import _preflight

parser = argparse.ArgumentParser()
parser.add_argument('--scene', choices=('t02', 't04'), required=True)
parser.add_argument('--catalog', type=Path, required=True)
args = parser.parse_args()
if os.environ.get('CUDA_VISIBLE_DEVICES') != '': raise RuntimeError('CUDA must be explicitly hidden')
data = json.loads(args.catalog.read_text())
if data['scene'] != args.scene or data['new_input_bytes_rehashed'] is not False:
    raise RuntimeError('expected metadata-only scene draft')
base = Path(__file__).resolve().parents[2]
source = base / '20261105_reliable_allocation_v1/r2' / args.scene / 'source/python'
sys.path.insert(0, str(source))
import fsgr.feature_cache as actual
if sha(actual.__file__) != 'be2d66fdfb3b002016b4bf0e5f73667afc4ee67e86cad23517832525532b11e8':
    raise RuntimeError('actual cache source changed')
cache = actual.FeatureCache(data['cache_dir'])
stems = sorted(data['train'])
dataset = SimpleNamespace(image_filenames=[data['train'][stem]['image']['path'] for stem in stems])
model = SimpleNamespace(_feature_cache=cache, _idx_to_stem=dict(enumerate(stems)), _vggt=None,
                        config=SimpleNamespace(vggt_checkpoint=data['teacher_snapshot']))
trainer = SimpleNamespace(pipeline=SimpleNamespace(model=model, datamanager=SimpleNamespace(train_dataset=dataset)))
names, _ = _preflight(trainer, data, actual.FeatureCache)
print(json.dumps({'status': 'PASS_ACTUAL_CACHE_METADATA_WITH_SYNTHETIC_DATASET', 'scene': args.scene,
    'training_stems': len(names), 'actual_trainer_dataset_or_camera_mapping': False,
    'new_byte_hash': False, 'teacher_loaded': False, 'gpu_used': False}, sort_keys=True))
