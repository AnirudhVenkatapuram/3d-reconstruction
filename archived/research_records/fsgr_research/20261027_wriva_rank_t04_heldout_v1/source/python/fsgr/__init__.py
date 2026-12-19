"""Feature-Steered Gaussian Refinement (FSGR).

Importing :mod:`fsgr` does *not* pull in nerfstudio or gsplat -- those are only
loaded when you actually instantiate :class:`fsgr.model.FsgrModel` or call
:func:`fsgr.method_config.fsgr_method`.  This keeps ``pytest`` fast and CPU-only.
"""

from . import feature_cache, feature_extraction, losses  # noqa: F401

__all__ = ["feature_cache", "feature_extraction", "losses"]
__version__ = "0.1.0"
