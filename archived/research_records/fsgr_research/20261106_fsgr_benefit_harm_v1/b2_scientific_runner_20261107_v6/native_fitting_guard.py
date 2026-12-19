"""Training-only camera/batch guard for actual N or disabled-wrapper Z."""
from contextlib import contextmanager
from pathlib import Path
import types
import torch
from catalog import stat_signature


def _index(value):
    if isinstance(value, torch.Tensor):
        if value.numel() != 1: raise RuntimeError('camera/batch index must be scalar')
        value = value.item()
    if type(value) is not int: raise RuntimeError('camera/batch index must be integer')
    return value


@contextmanager
def fitting_only(trainer, arm, catalog):
    if arm not in ('N', 'Z'): raise ValueError('native or wrapper only')
    model = trainer.pipeline.model; names = list(trainer.pipeline.datamanager.train_dataset.image_filenames)
    stems = [Path(p).stem for p in names]; rows = catalog['train']
    if len(set(stems)) != len(stems) or set(stems) != set(rows) or set(stems) & set(catalog['heldout_stems']):
        raise RuntimeError('fitting-view inventory differs from locked split')
    for name, stem in zip(names, stems):
        if str(Path(name).resolve(strict=True)) != rows[stem]['image']['path'] or stat_signature(name) != rows[stem]['image']:
            raise RuntimeError('training image path/identity differs from locked split')
    if arm == 'Z' and getattr(model, '_vggt', None) is not None: raise RuntimeError('disabled wrapper loaded a teacher')
    methods = ('get_outputs', 'get_loss_dict')
    previous = {name: (name in vars(model), vars(model).get(name)) for name in methods}
    outputs, loss = model.get_outputs, model.get_loss_dict
    current = {'index': None}
    def guarded_outputs(_model, camera):
        if not _model.training: raise RuntimeError('fitting scope forbids eval rendering')
        metadata = getattr(camera, 'metadata', None)
        if not isinstance(metadata, dict) or 'cam_idx' not in metadata: raise RuntimeError('camera index missing')
        index = _index(metadata['cam_idx'])
        if index < 0 or index >= len(stems): raise RuntimeError('camera index is outside fitting split')
        current['index'] = index
        return outputs(camera)
    def guarded_loss(_model, output, batch, metrics_dict=None):
        if not _model.training or current['index'] is None: raise RuntimeError('no matching fitting camera')
        if _index(batch.get('image_idx')) != current['index']: raise RuntimeError('batch image differs from fitting camera')
        result = loss(output, batch, metrics_dict)
        if 'perceptual_vggt' in result or (arm == 'Z' and getattr(_model, '_vggt', None) is not None):
            raise RuntimeError('feature teacher/loss appeared in N/Z')
        current['index'] = None
        return result
    try:
        model.get_outputs = types.MethodType(guarded_outputs, model)
        model.get_loss_dict = types.MethodType(guarded_loss, model)
        yield {'status': 'FITTING_ONLY_GUARD_INSTALLED', 'cameras': len(stems), 'arm': arm}
    finally:
        for name, (had_own, value) in previous.items():
            if had_own: setattr(model, name, value)
            elif name in vars(model): delattr(model, name)
