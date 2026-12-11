"""CPU-only historical discovery input audit. Does not release B1/B2."""
import hashlib
import json
import math
import os
from pathlib import Path
import sys

from PIL import Image


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def read(path):
    with Path(path).open() as f:
        return json.load(f)


def safe_child(root, name):
    root = Path(root).resolve(strict=True)
    path = (root / name).resolve(strict=True)
    if path == root or root not in path.parents:
        raise ValueError(f'path escapes input root: {name}')
    return path


def canonical_training_image(pack, name, canonical_images):
    """Permit only images/<stem>.png -> exact canonical-images/<stem>.png."""
    relative = Path(name)
    if relative.is_absolute() or len(relative.parts) != 2 or relative.parts[0] != 'images' or relative.suffix != '.png':
        raise ValueError(f'unexpected fitting image path: {name}')
    lexical = Path(pack) / relative
    canonical_dir = Path(canonical_images).resolve(strict=True)
    expected = (canonical_dir / relative.name).resolve(strict=True)
    if expected.parent != canonical_dir:
        raise ValueError(f'canonical image escapes allowed directory: {name}')
    resolved = lexical.resolve(strict=True)
    if resolved != expected:
        raise ValueError(f'fitting image does not resolve to exact canonical name: {name}')
    return resolved


def check_scene(spec):
    issues, details = [], {}
    pack = Path(spec['pack'])
    transforms_path = pack / 'transforms.json'
    transforms = read(transforms_path)
    transform_sha = sha(transforms_path)
    plan = read(spec['attention_plan'])
    provenance = read(spec['attention_provenance'])
    attention_manifest = read(spec['attention_manifest'])
    token = read(spec['token_provenance'])
    token_index = read(Path(spec['token_dir']) / 'index.json')
    old_plan = read(spec['prefix_source_plan'])
    canonical_manifest = read(spec['canonical_manifest'])
    if sha(spec['canonical_manifest']) != spec['canonical_manifest_expected_sha256']:
        issues.append('canonical manifest digest mismatch')
    canonical_entries = canonical_manifest['images']
    canonical_index = {x['image']: x for x in canonical_entries}
    if len(canonical_index) != len(canonical_entries):
        issues.append('canonical manifest has duplicate image paths')
    details['canonical_manifest_sha256'] = sha(spec['canonical_manifest'])
    if (set(plan.get('checkpoint_sha256', {}).values()) != set(spec['teacher_expected_sha256s']) or
        plan.get('checkpoint_sha256') != provenance.get('checkpoint_sha256') or
        Path(plan.get('checkpoint', '')).resolve() != Path(spec['teacher_snapshot']).resolve() or
        Path(token.get('vggt_checkpoint', '')).resolve() != Path(spec['teacher_snapshot']).resolve()):
        issues.append('attention checkpoint record or token snapshot path differs from pinned live teacher')
    old_resolved = {}
    for name, expected in old_plan['input_sha256'].items():
        old_resolved.setdefault(str(Path(name).resolve()), []).append(expected)
    details['transform_sha256'] = transform_sha
    details['metadata_sha256'] = {str(p): sha(p) for p in [spec['attention_plan'],
        spec['attention_provenance'], spec['attention_manifest'], spec['token_provenance'],
        Path(spec['token_dir']) / 'index.json', spec['prefix_source_plan']]}
    if Path(plan['pack']).resolve() != pack.resolve() or Path(token['pack']).resolve() != pack.resolve() or Path(old_plan['pack']).resolve() != pack.resolve():
        issues.append('attention/token/prefix source pack differs')
    if any(obj.get('transforms_sha256') != transform_sha for obj in (plan, provenance, attention_manifest, token)):
        issues.append('attention/token transforms hash differs from actual')
    if old_plan['input_sha256'].get(str(transforms_path.resolve())) != transform_sha:
        # Legacy absolute aliases are resolved below instead of literal-matched.
        matches = old_resolved.get(str(transforms_path.resolve()), [])
        if matches != [transform_sha]:
            issues.append('prefix source plan does not pin actual transform bytes')
    splits = {kind: transforms[kind + '_filenames'] for kind in ('train', 'val', 'test')}
    for kind, names in splits.items():
        if len(names) != spec['split_counts'][kind] or len(set(names)) != len(names):
            issues.append(f'{kind}: count or uniqueness mismatch')
    if any(set(splits[a]) & set(splits[b]) for a, b in [('train','val'),('train','test'),('val','test')]):
        issues.append('split filenames overlap')
    all_names = sum((splits[k] for k in ('train', 'val', 'test')), [])
    stems = [Path(n).stem for n in all_names]
    if len(set(stems)) != len(stems):
        issues.append('split stems are not globally unique')
    frame_list = transforms['frames']
    frames = {f['file_path']: f for f in frame_list}
    if len(frames) != len(frame_list) or set(frames) != set(all_names):
        issues.append('frame names do not equal split union')
    details['splits'] = splits
    for kind, names in splits.items():
        subset_path = pack / f'transforms_{kind}.json'
        subset = read(subset_path)
        subset_frames = subset['frames']
        subset_map = {f['file_path']: f for f in subset_frames}
        if (len(subset_map) != len(subset_frames) or set(subset_map) != set(names) or
            any(frames.get(n) != subset_map[n] for n in subset_map)):
            issues.append(f'{kind}: subset transforms do not match main frames')
        details.setdefault('subset_sha256', {})[kind] = sha(subset_path)
    train_names = splits['train']
    train_stems = {Path(n).stem for n in train_names}
    if not provenance.get('train_only') or not token.get('train_only'):
        issues.append('source provenance does not assert train-only')
    if set(plan['training_stems']) != train_stems or set(attention_manifest['training_stems']) != train_stems:
        issues.append('attention training stems differ')
    contexts = provenance['context_membership']
    if contexts != plan['context_membership'] or contexts != attention_manifest['context_membership'] or set(contexts) != train_stems:
        issues.append('attention context manifests disagree or lack train stems')
    for target, context in contexts.items():
        if len(context) != 4 or len(set(context)) != 4 or context[0] != target or not set(context) <= train_stems:
            issues.append(f'{target}: invalid or non-training attention context')
    index_entries = token_index['entries']
    indexed = {x['stem']: x for x in index_entries}
    if len(indexed) != len(index_entries) or set(indexed) != train_stems:
        issues.append('token-cache index does not exactly match train stems')
    if set(token['input_sha256']) != set(train_names) or set(plan['input_sha256']) != set(train_names) or set(provenance['input_sha256']) != set(train_names):
        issues.append('teacher provenance training image IDs do not exactly match split')
    expected_cache = set(train_stems)
    if set(token['cache_sha256']) != {s + '.npz' for s in expected_cache} | {'index.json'}:
        issues.append('token-cache provenance inventory is incomplete or has extra entries')
    token_rows = []
    for stem, entry in indexed.items():
        name = entry['npz']
        if name != stem + '.npz':
            issues.append(f'{stem}: token index filename mismatch')
        p = safe_child(spec['token_dir'], name)
        observed = sha(p)
        if token['cache_sha256'].get(name) != observed:
            issues.append(f'{stem}: token-cache hash mismatch')
        token_rows.append({'stem': stem, 'filename': name, 'sha256': observed})
    if token['cache_sha256'].get('index.json') != sha(Path(spec['token_dir']) / 'index.json'):
        issues.append('token-cache index hash mismatch')
    details['token_cache'] = token_rows
    rows = []
    for name in train_names:
        path = canonical_training_image(pack, name, spec['canonical_images'])
        frame = frames[name]
        expected_maps = [obj['input_sha256'] for obj in (plan, provenance, token)]
        actual = sha(path)
        if any(m.get(name) != actual for m in expected_maps):
            issues.append(f'{name}: training RGB provenance digest mismatch')
        canonical_entry = canonical_index.get(name)
        if canonical_entry is None or canonical_entry.get('image_sha256') != actual:
            issues.append(f'{name}: canonical manifest digest mismatch')
        old_matches = old_resolved.get(str(path.resolve()), [])
        if old_matches != [actual]:
            issues.append(f'{name}: prefix source plan does not pin fitting RGB bytes')
        with Image.open(path) as im:
            size = list(im.size)
        if size != [frame.get('w'), frame.get('h')]:
            issues.append(f'{name}: image dimensions disagree with camera')
        matrix = frame.get('transform_matrix', [])
        numeric = [v for row in matrix if isinstance(row, list) for v in row]
        if len(matrix) != 4 or any(not isinstance(row, list) or len(row) != 4 for row in matrix) or len(numeric) != 16 or not all(isinstance(v, (int,float)) and math.isfinite(v) for v in numeric):
            issues.append(f'{name}: malformed camera transform')
        for k in ('fl_x', 'fl_y', 'cx', 'cy'):
            if not isinstance(frame.get(k), (int,float)) or not math.isfinite(frame[k]):
                issues.append(f'{name}: missing or nonfinite camera {k}')
        rows.append({'name': name, 'sha256': actual, 'size_wh': size})
    details['train_rgb'] = rows
    prefix_results = []
    for meta_path in spec['prefix_metadata']:
        meta = read(meta_path)
        if meta.get('step') != 1000 or meta.get('next_step') != 1001 or meta.get('first_forward', {}).get('stem') not in train_stems:
            issues.append(f'{meta_path}: prefix step/first training view mismatch')
        prefix_results.append({'path': str(meta_path), 'metadata_sha256': sha(meta_path),
            'checkpoint': meta.get('checkpoint'), 'checkpoint_sha256_recorded': meta.get('checkpoint_sha256'),
            'sidecar_sha256_recorded': meta.get('sidecar_sha256'),
            'first_forward_stem': meta.get('first_forward', {}).get('stem')})
    details['prefixes'] = prefix_results
    return {'status': 'PASS' if not issues else 'FAIL', 'issues': issues, **details}


def main():
    if len(sys.argv) != 3:
        raise SystemExit('usage: audit.py SPEC_JSON OUTPUT_JSON (must not exist)')
    spec_path, output = map(Path, sys.argv[1:])
    spec = read(spec_path)
    result = {'spec_sha256': sha(spec_path), 'slurm_job_id': os.environ.get('SLURM_JOB_ID'),
              'scenes': {}, 'status': 'ERROR', 'limitations': spec['limitations']}
    try:
        b2 = read(spec['b2_draft'])
        result['b2_draft_sha256'] = sha(spec['b2_draft'])
        if result['b2_draft_sha256'] != spec['b2_draft_expected_sha256']:
            raise ValueError('B2 draft digest changed')
        if set(b2['tasks']['capture']) != set(spec['scenes']):
            raise ValueError('B2 draft capture list differs from audit spec')
        result['teacher'] = {}
        for file, expected in spec['teacher_files'].items():
            actual = sha(file)
            result['teacher'][file] = {'expected': expected, 'actual': actual}
        for scene, scene_spec in spec['scenes'].items():
            result['scenes'][scene] = check_scene(scene_spec)
        result['status'] = 'PASS' if all(v['status']=='PASS' for v in result['scenes'].values()) and all(v['expected']==v['actual'] for v in result['teacher'].values()) else 'FAIL'
    except Exception as exc:
        result['error'] = f'{type(exc).__name__}: {exc}'
    with output.open('x') as f:
        json.dump(result, f, indent=2); f.write('\n')
    if result['status'] != 'PASS':
        raise SystemExit(1)


if __name__ == '__main__': main()
