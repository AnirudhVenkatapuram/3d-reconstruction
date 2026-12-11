"""Compare exact image bytes and decoded RGB between old/new t02 test lists.

Read-only data audit, not a quality or model-output inspection. Exact mismatch
does not rule out resampling, cropping, different color conversions, or overlap
with historical views outside the fixed input manifests. No automatic selection.
"""
from pathlib import Path
from datetime import datetime, timezone
from PIL import Image
import hashlib
import json
import os

BASE = Path('/scratch/qzf7nj/wriva')
PACKS = {
    'current_t02': BASE / 'paper1_v2/splits/t02/heldout/100',
    'old_nested': BASE / 'wriva_work_exports/t02_v01_s00_input_nested_100',
    'old_nested_train_incl': BASE / 'wriva_work_exports/t02_v01_s00_input_nested_100_train_incl',
    'old_interleaved': BASE / 'wriva_work_exports/t02_v01_s00_input_locked_v2_100_interleaved',
}
OUT = Path(__file__).resolve().parent


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_pack(path):
    manifest = path / 'transforms_test.json'
    if not manifest.is_file():
        return {'manifest': str(manifest), 'status': 'MISSING_MANIFEST', 'records': []}
    data = json.loads(manifest.read_text())
    records = []
    for frame in data['frames']:
        image_path = (path / frame['file_path']).resolve(strict=True)
        with Image.open(image_path) as image:
            rgb = image.convert('RGB')
            pixel_hash = hashlib.sha256(rgb.tobytes()).hexdigest()
            size = list(rgb.size)
        records.append({'frame': frame['file_path'], 'image_path': str(image_path),
                        'byte_sha256': digest(image_path), 'rgb_sha256': pixel_hash,
                        'rgb_size': size})
    return {'manifest': str(manifest), 'status': 'PRESENT', 'manifest_sha256': digest(manifest), 'records': records}


def main():
    packs = {name: read_pack(path) for name, path in PACKS.items()}
    matches = []
    for current in packs['current_t02']['records']:
        for name, pack in packs.items():
            if name == 'current_t02':
                continue
            for old in pack['records']:
                same_bytes = current['byte_sha256'] == old['byte_sha256']
                same_rgb = current['rgb_size'] == old['rgb_size'] and current['rgb_sha256'] == old['rgb_sha256']
                if same_bytes or same_rgb:
                    matches.append({'current': current['frame'], 'old_pack': name,
                                    'old': old['frame'], 'same_bytes': same_bytes,
                                    'same_decoded_rgb': same_rgb})
    result = {'created_utc': datetime.now(timezone.utc).isoformat(),
              'slurm_job_id': os.environ.get('SLURM_JOB_ID'),
              'script_sha256': digest(Path(__file__).resolve()),
              'status': 'COMPLETE_EXACT_CHECK' if all(p['status'] == 'PRESENT' for p in packs.values()) else 'PARTIAL_MISSING_MANIFEST',
              'scope': 'exact bytes and decoded RGB of four fixed t02 test manifests',
              'limitation': 'no match does not rule out resized, cropped, recoded or uninspected historical exposures',
              'packs': packs, 'matches': matches}
    output = OUT / ('RESULTS_' + str(os.environ.get('SLURM_JOB_ID', 'NO_SLURM')) + '.json')
    with output.open('x') as file:
        json.dump(result, file, indent=2)
        file.write('\n')
    print(json.dumps({'output': str(output), 'counts': {k: len(v['records']) for k, v in packs.items()},
                      'matches': matches}))


if __name__ == '__main__':
    main()
