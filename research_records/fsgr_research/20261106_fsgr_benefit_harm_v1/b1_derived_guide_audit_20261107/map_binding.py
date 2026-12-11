"""Candidate B3 train-view map binding; never mutates token-cache guides.

This module is not installed in the trainer and is not a scientific release.
"""
from hashlib import sha256
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F


def _digest(path):
    h = sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


class TrainMapBinding:
    """Bind locked map files to exact ordered fitting stems and batch indices.

    Each file is an old NPZ with ``aligned`` and ``shifted`` arrays. The old
    shifted array is checked but not used: the B3 plan instead shifts *after*
    mapping to render dimensions. Per-stem final-pixel offsets must be supplied
    and frozen externally before use. Full-frame resize is the only supported
    transform; crops or unknown spatial transforms fail closed.
    """

    def __init__(self, ordered_train_stems, entries, offsets, *, spatial_policy):
        self.stems = tuple(ordered_train_stems)
        if not self.stems or len(set(self.stems)) != len(self.stems):
            raise ValueError('training stems must be unique and nonempty')
        if set(entries) != set(self.stems) or set(offsets) != set(self.stems):
            raise ValueError('maps and offsets must cover exactly the train stems')
        if spatial_policy != 'full_frame_resize_bilinear_align_corners_false':
            raise ValueError('unknown spatial transformation or crop')
        self.entries = {s: dict(entries[s]) for s in self.stems}
        self.offsets = {s: tuple(offsets[s]) for s in self.stems}
        self._arrays = {}
        for s in self.stems:
            if len(self.offsets[s]) != 2 or any(type(v) is not int for v in self.offsets[s]):
                raise ValueError(f'{s}: shift must contain two integer pixel offsets')
            path = Path(self.entries[s]['path'])
            expected = self.entries[s]['sha256']
            if path.stem != s or _digest(path) != expected:
                raise ValueError(f'{s}: guide path or digest mismatch')
            with np.load(path, allow_pickle=False) as data:
                if set(data.files) != {'aligned', 'shifted'}:
                    raise ValueError(f'{s}: unexpected guide format')
                aligned, old_shifted = data['aligned'].copy(), data['shifted'].copy()
            if (aligned.ndim != 2 or min(aligned.shape) < 1 or
                old_shifted.shape != aligned.shape or
                not np.isfinite(aligned).all() or not np.isfinite(old_shifted).all() or
                aligned.min() < 0 or aligned.max() > 1 or
                not np.array_equal(np.sort(aligned.ravel()), np.sort(old_shifted.ravel()))):
                raise ValueError(f'{s}: invalid aligned/old-shifted map values')
            self._arrays[s] = aligned

    def get_map(self, *, camera_index, batch_index, model_stem, render_hw, condition, device):
        if type(camera_index) is not int or type(batch_index) is not int:
            raise ValueError('camera and batch indices must be Python integers')
        if camera_index != batch_index or not 0 <= batch_index < len(self.stems):
            raise ValueError('camera/batch index mismatch or out-of-range')
        stem = self.stems[batch_index]
        if stem != model_stem:
            raise ValueError('model stem does not match actual batch')
        if condition not in ('aligned', 'shifted'):
            raise ValueError('unsupported map condition')
        if len(render_hw) != 2 or any(type(v) is not int or v < 1 for v in render_hw):
            raise ValueError('invalid render dimensions')
        source = torch.from_numpy(self._arrays[stem].copy()).to(device=device, dtype=torch.float32)
        final = F.interpolate(source[None, None], size=render_hw, mode='bilinear',
                              align_corners=False)[0, 0]
        if condition == 'shifted':
            dy, dx = self.offsets[stem]
            if dy % render_hw[0] == 0 and dx % render_hw[1] == 0:
                raise ValueError('shift is spatially null at this render size')
            shifted = torch.roll(final, shifts=(dy, dx), dims=(0, 1))
            if torch.equal(final, shifted):
                raise ValueError('shift produced no actual map change')
            if not torch.equal(torch.sort(final.flatten()).values,
                               torch.sort(shifted.flatten()).values):
                raise RuntimeError('shift changed final map histogram')
            final = shifted
        if final.requires_grad or not torch.isfinite(final).all():
            raise RuntimeError('bound map must be detached and finite')
        return final
