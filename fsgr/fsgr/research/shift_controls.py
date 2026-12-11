"""Training-only positional controls; none are semantic importance maps."""
import numpy as np


def rank_map(values):
    values = np.asarray(values)
    if values.ndim != 2 or not np.isfinite(values).all():
        raise ValueError('Expected a finite two-dimensional map')
    _, inverse, counts = np.unique(values.ravel(), return_inverse=True, return_counts=True)
    mid = (counts.cumsum() - .5 * counts) / values.size
    return mid[inverse].reshape(values.shape).astype(np.float16)


def positional_controls(maps, offsets):
    if len(maps) < 2 or set(maps) != set(offsets):
        raise ValueError('Need matching training maps and offsets')
    shape = next(iter(maps.values())).shape
    if any(m.shape != shape or not np.isfinite(m).all() or m.min() < 0 or m.max() > 1 for m in maps.values()):
        raise ValueError('Expected matching finite rank maps in [0,1]')
    total = sum(m.astype(np.float64) for m in maps.values())
    for stem, a in sorted(maps.items()):
        dy, dx = offsets[stem]
        other = (total - a.astype(np.float64)) / (len(maps) - 1)
        # Remove only a shared ROW profile; do not remove the entire template.
        residual = a.astype(np.float64) - other.mean(axis=1, keepdims=True)
        yield stem, dict(aligned=a.copy(), vertical=np.roll(a, dy, axis=0),
            horizontal=np.roll(a, dx, axis=1), shifted=np.roll(a, (dy, dx), axis=(0, 1)),
            residual=rank_map(residual), template=rank_map(other))
