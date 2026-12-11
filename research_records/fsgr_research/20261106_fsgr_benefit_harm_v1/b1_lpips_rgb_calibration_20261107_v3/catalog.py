"""Derive metadata-only B2 binding catalogs from a prior CPU audit receipt.

Actual input bytes are NOT rehashed here. This catalog is a draft, not a data
lock, B1 pass or GPU release. Run full byte verification on CPU before release.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent
BASE = ROOT.parent
AUDIT_DIR = BASE / 'b1_discovery_data_audit_20261107_v2'
RESULT = AUDIT_DIR / 'RESULT_22611991.json'
SPEC = AUDIT_DIR / 'SPEC_DRAFT.json'
TOKEN_AUDIT = BASE.parent / '20261106_understanding_allocation_v1/u1/source_worker/token_cache_audit_v1/RESULTS.json'
RESULT_SHA = '63a8106859352b3b780ad670c7ff61928eae3cb7780c5aebe3609e55053fc54e'
SPEC_SHA = '4fc22708c176ddd851230070f53e21b9c7312464086c010b8f7ca2027eb3abd5'
TOKEN_AUDIT_SHA = '392cef810ced69a63cf9070c081f5e5b9a02a99589326144a0315dabdcdf8c28'


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda: f.read(1024 * 1024), b''): h.update(b)
    return h.hexdigest()


def stat_signature(path):
    p = Path(path).resolve(strict=True)
    s = p.stat()
    if not p.is_file(): raise RuntimeError('input is not a file: ' + str(p))
    return {'path': str(p), 'device': s.st_dev, 'inode': s.st_ino,
            'size': s.st_size, 'mtime_ns': s.st_mtime_ns}


def make_catalog(scene):
    if scene not in ('t02', 't04'): raise ValueError('unsupported capture')
    if sha(RESULT) != RESULT_SHA or sha(SPEC) != SPEC_SHA or sha(TOKEN_AUDIT) != TOKEN_AUDIT_SHA:
        raise RuntimeError('audited source receipt or spec changed')
    result = json.loads(RESULT.read_text()); spec = json.loads(SPEC.read_text())
    if result.get('status') != 'PASS' or result.get('slurm_job_id') != '22611991' or result.get('spec_sha256') != SPEC_SHA:
        raise RuntimeError('CPU discovery audit did not pass')
    evidence = result['scenes'][scene]; source = spec['scenes'][scene]
    if evidence.get('status') != 'PASS' or evidence.get('issues') != []:
        raise RuntimeError('capture audit did not pass')
    train = evidence['splits']['train']; held = evidence['splits']['val'] + evidence['splits']['test']
    if len(train) != source['split_counts']['train'] or set(train) & set(held):
        raise RuntimeError('unexpected fitting split')
    stems = [Path(x).stem for x in train]
    held_stems = [Path(x).stem for x in held]
    if len(set(stems)) != len(stems) or set(stems) & set(held_stems):
        raise RuntimeError('ambiguous train or held-out stems')
    token_audit = json.loads(TOKEN_AUDIT.read_text())
    if token_audit.get('status') != 'PASS_ENUMERATED' or token_audit.get('job_id') != '22555695':
        raise RuntimeError('historical token header audit did not pass')
    if token_audit[scene]['headers'].get('tokens.npy:(1369, 2048):float16:fortran=False') != len(train):
        raise RuntimeError('token header audit coverage differs')
    rgb = {Path(row['name']).stem: row for row in evidence['train_rgb']}
    tokens = {row['stem']: row for row in evidence['token_cache']}
    if len(rgb) != len(train) or len(tokens) != len(train) or set(rgb) != set(stems) or set(tokens) != set(stems):
        raise RuntimeError('audit does not cover exact fitting stems')
    pack = Path(source['pack']).resolve(strict=True)
    token_dir = Path(source['token_dir']).resolve(strict=True)
    canonical = Path(source['canonical_images']).resolve(strict=True)
    rows = {}
    for name in train:
        stem = Path(name).stem
        if Path(name) != Path('images') / (stem + '.png') or tokens[stem]['filename'] != stem + '.npz':
            raise RuntimeError('unexpected audited stem/filename')
        rgb_path = (pack / name).resolve(strict=True)
        if rgb_path != (canonical / (stem + '.png')).resolve(strict=True):
            raise RuntimeError('training image no longer resolves to audited canonical file')
        token_path = (token_dir / tokens[stem]['filename']).resolve(strict=True)
        if token_path.parent != token_dir:
            raise RuntimeError('token path escapes audited cache')
        rows[stem] = {'image': stat_signature(rgb_path), 'image_sha256_from_audit': rgb[stem]['sha256'],
                      'guide': stat_signature(token_path), 'guide_sha256_from_audit': tokens[stem]['sha256'],
                      'tokens_shape': [1369, 2048]}
    teacher_root = Path(source['teacher_snapshot']).resolve(strict=True)
    teacher = {}
    for name in ('config.json', 'model.safetensors'):
        declared = str(Path(source['teacher_snapshot']) / name)
        item = result['teacher'].get(declared); expected = spec['teacher_files'].get(declared)
        if not item or item['actual'] != expected or item['expected'] != expected:
            raise RuntimeError('audited teacher identity missing or inconsistent')
        teacher[name] = {'file': stat_signature(declared), 'sha256_from_audit': expected}
    return {'schema': 'B2_BINDING_CATALOG_DRAFT_V1', 'scene': scene,
        'prior_audit_job_id': '22611991', 'prior_audit_result_sha256': RESULT_SHA,
        'prior_audit_spec_sha256': SPEC_SHA, 'new_input_bytes_rehashed': False,
        'prior_token_header_audit_sha256': TOKEN_AUDIT_SHA,
        'teacher_snapshot': str(teacher_root), 'teacher_files': teacher,
        'cache_dir': str(token_dir), 'train': rows, 'heldout_stems': sorted(held_stems),
        'limitations': ['metadata snapshot, not fresh byte verification',
                        'cached tokens only gate matched-GT branch; historical token teacher hash unknown',
                        'does not verify actual initialized trainer or GPU teacher']}


def write_once(path, value):
    fd = os.open(str(path), os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
    with os.fdopen(fd, 'w') as f:
        json.dump(value, f, sort_keys=True, indent=2); f.write('\n'); f.flush(); os.fsync(f.fileno())
    directory_fd = os.open(str(Path(path).parent), os.O_RDONLY | os.O_DIRECTORY)
    try: os.fsync(directory_fd)
    finally: os.close(directory_fd)


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('--scene', choices=('t02', 't04'), required=True)
    p.add_argument('--output', type=Path, required=True); args = p.parse_args()
    catalog = make_catalog(args.scene); write_once(args.output, catalog)
    print(json.dumps({'scene': args.scene, 'train': len(catalog['train']), 'status': 'DRAFT_METADATA_ONLY'}))
