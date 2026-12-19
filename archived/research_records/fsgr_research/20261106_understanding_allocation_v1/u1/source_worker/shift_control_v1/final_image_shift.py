"""Final-image attention displacement reference for the U1 design audit.

The caller must perform image crop/resize first and pass the attention map in
that final image coordinate system. Error weighting is intentionally external.
"""
import numpy as np


def half_image_shift(attention, image_shape):
    """Toroidally shift by (floor(H/2), floor(W/2)); return detached copy.

    Shape must equal the final training image shape. Input must be a finite,
    nonempty floating point 2-D map in [0,1]. No error map is accepted, so the
    caller cannot accidentally shift the product through this interface.
    """
    if not isinstance(attention, np.ndarray) or attention.ndim != 2 or not np.issubdtype(attention.dtype, np.floating):
        raise ValueError('attention must be a two-dimensional floating NumPy array')
    if not isinstance(image_shape, (tuple, list)) or len(image_shape) != 2 or any(type(x) is not int or x <= 0 for x in image_shape):
        raise ValueError('image_shape must contain two positive integers')
    if attention.shape != tuple(image_shape):
        raise ValueError('attention must already be aligned to final image shape')
    if not np.isfinite(attention).all() or (attention < 0).any() or (attention > 1).any():
        raise ValueError('attention must be finite and within [0,1]')
    h, w = attention.shape
    return np.roll(attention, (h // 2, w // 2), axis=(0, 1)).copy()
