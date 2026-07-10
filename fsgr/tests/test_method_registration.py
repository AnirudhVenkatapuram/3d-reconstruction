"""Smoke-test the Nerfstudio entry point.

These tests are skipped automatically when ``nerfstudio`` is not importable
(so e.g. a CI box without GPU/torchvision can still run the rest of the
suite).
"""

from __future__ import annotations

import pytest

nerfstudio = pytest.importorskip("nerfstudio")


def test_method_specification_loads() -> None:
    from fsgr.method_config import fsgr_method
    from nerfstudio.plugins.types import MethodSpecification

    assert isinstance(fsgr_method, MethodSpecification)
    assert fsgr_method.config.method_name == "fsgr"
    assert fsgr_method.description.startswith("Feature-Steered")


def test_model_config_extends_splatfacto() -> None:
    from fsgr.config import FsgrModelConfig
    from nerfstudio.models.splatfacto import SplatfactoModelConfig

    cfg = FsgrModelConfig()
    assert isinstance(cfg, SplatfactoModelConfig)
    # FSGR-specific knobs are present and non-default-trivial.
    assert cfg.alpha == pytest.approx(1.0)
    assert cfg.beta == pytest.approx(0.1)
    assert cfg.densify_saliency_lambda == pytest.approx(2.0)
    assert cfg.feature_cache_dir is None
