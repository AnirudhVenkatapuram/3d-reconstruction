"""Standalone gsplat-only FSGR trainer (ablation rig).

Used for fast experimental iteration outside Nerfstudio.  None of these
modules import nerfstudio at top level so they're safe to import in CPU-only
test environments.
"""

from . import data  # noqa: F401
