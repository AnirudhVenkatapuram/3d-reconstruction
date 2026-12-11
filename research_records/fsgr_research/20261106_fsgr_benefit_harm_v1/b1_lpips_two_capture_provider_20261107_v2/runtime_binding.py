"""Fail-closed B2 camera/cache/teacher binding around a training scope.

This is a candidate. A file metadata check is not a content hash, and a
checkpoint path alone does not prove the weights resident in GPU memory.
"""
from contextlib import contextmanager
import json
from pathlib import Path
import re
import types
import torch
from catalog import sha, stat_signature


def load_catalog(path, expected_sha256, capture, *, require_byte_audit=True):
    if sha(path) != expected_sha256: raise RuntimeError('binding catalog hash changed')
    catalog = json.loads(Path(path).read_text())
    if catalog.get('scene') != capture or catalog.get('schema') != 'B2_BINDING_CATALOG_DRAFT_V1':
        raise RuntimeError('binding catalog capture/schema mismatch')
    if require_byte_audit and catalog.get('new_input_bytes_rehashed') is not True:
        raise RuntimeError('catalog is metadata only; current CPU byte audit required')
    if require_byte_audit and (not re.fullmatch(r'\d+', str(catalog.get('byte_rehash_job_id', ''))) or
            not re.fullmatch(r'[0-9a-f]{64}', str(catalog.get('byte_rehash_source_catalog_sha256', '')))):
        raise RuntimeError('catalog byte-audit provenance missing')
    if not catalog.get('train') or set(catalog['train']) & set(catalog['heldout_stems']):
        raise RuntimeError('missing training stems or held-out overlap')
    return catalog


def _check_stat(expected):
    if stat_signature(expected['path']) != expected:
        raise RuntimeError('locked input metadata changed: ' + expected['path'])


def _preflight(trainer, catalog, expected_cache_class):
    model, dm = trainer.pipeline.model, trainer.pipeline.datamanager
    rows = catalog['train']; names = list(dm.train_dataset.image_filenames)
    actual_stems = [Path(path).stem for path in names]
    if len(set(actual_stems)) != len(actual_stems) or set(actual_stems) != set(rows):
        raise RuntimeError('actual fitting image stems differ from catalog')
    if getattr(model, '_idx_to_stem', None) != dict(enumerate(actual_stems)):
        raise RuntimeError('actual model camera-to-stem mapping differs from dataset')
    if any(str(Path(path).resolve(strict=True)) != rows[stem]['image']['path'] for path, stem in zip(names, actual_stems)):
        raise RuntimeError('actual fitting image path differs from catalog')
    cache = getattr(model, '_feature_cache', None)
    if type(cache) is not expected_cache_class or str(Path(cache.root).resolve(strict=True)) != catalog['cache_dir']:
        raise RuntimeError('actual token cache root differs from catalog')
    entries = list(cache.entries())
    by_stem = {entry.stem: entry for entry in entries}
    if len(by_stem) != len(entries) or set(by_stem) != set(rows):
        raise RuntimeError('actual token cache entries differ from fitting stems')
    if not isinstance(getattr(cache, '_entries', None), dict) or set(cache._entries) != set(rows) or any(cache._entries[k] is not by_stem[k] for k in rows):
        raise RuntimeError('actual token cache internal lookup differs from entries')
    for stem, row in rows.items():
        _check_stat(row['image']); _check_stat(row['guide'])
        if stem not in cache or str(Path(by_stem[stem].npz_path).resolve(strict=True)) != row['guide']['path']:
            raise RuntimeError('actual token cache entry path differs: ' + stem)
    if str(Path(model.config.vggt_checkpoint).resolve(strict=True)) != catalog['teacher_snapshot']:
        raise RuntimeError('configured teacher snapshot differs')
    if getattr(model, '_vggt', None) is not None:
        raise RuntimeError('preloaded teacher has no live source verification')
    for row in catalog['teacher_files'].values(): _check_stat(row['file'])
    return actual_stems, by_stem


@contextmanager
def _bound_training_inputs(trainer, catalog, *, expected_cache_class, expected_teacher_class, teacher_spec):
    """Install after prefix verification, before teacher and route wrappers."""
    model = trainer.pipeline.model
    names, entries = _preflight(trainer, catalog, expected_cache_class)
    cache = model._feature_cache
    loaded_teacher = []
    method_names = ('_lookup_guide', '_maybe_load_vggt')
    originals = {name: (name in vars(model), vars(model).get(name)) for name in method_names}
    original_lookup, original_teacher = model._lookup_guide, model._maybe_load_vggt
    def lookup(_model, idx):
        if type(idx) is not int or idx < 0 or idx >= len(names):
            raise RuntimeError('invalid fitting camera index')
        stem = names[idx]
        if _model._idx_to_stem.get(idx) != stem:
            raise RuntimeError('camera-to-stem mapping changed')
        if _model._feature_cache is not cache or cache._entries.get(stem) is not entries[stem]:
            raise RuntimeError('token cache or entry object changed')
        row = catalog['train'][stem]
        _check_stat(row['guide'])
        if str(Path(entries[stem].npz_path).resolve(strict=True)) != row['guide']['path']:
            raise RuntimeError('guide entry path changed')
        guide, actual_stem = original_lookup(idx)
        if actual_stem != stem or guide is None or not isinstance(getattr(guide, 'tokens', None), torch.Tensor):
            raise RuntimeError('token-bearing guide missing or camera stem differs')
        if list(guide.tokens.shape) != row['tokens_shape']:
            raise RuntimeError('token-bearing guide has unexpected shape')
        return guide, actual_stem
    def teacher(_model):
        if str(Path(_model.config.vggt_checkpoint).resolve(strict=True)) != catalog['teacher_snapshot']:
            raise RuntimeError('teacher configuration changed')
        for row in catalog['teacher_files'].values(): _check_stat(row['file'])
        value = original_teacher()
        for row in catalog['teacher_files'].values(): _check_stat(row['file'])
        if type(value) is not expected_teacher_class or getattr(_model, '_vggt', None) is not value or value.training:
            raise RuntimeError('expected frozen eval teacher not loaded')
        if loaded_teacher and loaded_teacher[0] is not value:
            raise RuntimeError('live teacher instance changed during training')
        if not loaded_teacher:
            import teacher_attest
            local_teacher_spec=dict(teacher_spec,actual_teacher_configured_alias=str(_model.config.vggt_checkpoint))
            teacher_attest.verify(value, local_teacher_spec)
            loaded_teacher.append(value)
        if any(p.requires_grad or p.grad is not None for p in value.parameters()):
            raise RuntimeError('teacher parameters must be frozen and gradient-free')
        return value
    try:
        model._lookup_guide = types.MethodType(lookup, model)
        model._maybe_load_vggt = types.MethodType(teacher, model)
        yield {'status': 'BINDING_INSTALLED_REQUIRES_REAL_GPU_VERIFICATION',
               'scene': catalog['scene'], 'training_cameras': len(names),
               'teacher_path': catalog['teacher_snapshot'], 'token_role': 'matched_gt_branch_gate'}
    finally:
        for name, (had_own, old) in originals.items():
            if had_own: setattr(model, name, old)
            elif name in vars(model): delattr(model, name)


def bound_training_inputs(*args, **kwargs):
    raise RuntimeError('NOT RELEASED: bound training teacher attestation not authorized')
