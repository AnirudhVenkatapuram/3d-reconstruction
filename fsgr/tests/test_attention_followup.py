"""Check the controls actually isolate map placement and density strength."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from attention_followup import ARMS, template_maps


def test_uniform_has_no_spatial_preference():
    maps = {"a": np.eye(4, dtype=np.float16), "b": np.ones((4, 4), dtype=np.float16)}
    result = list(template_maps(maps))
    assert len(result) == 2
    for stem, uniform, template in result:
        assert np.array_equal(uniform, np.full((4, 4), .5, dtype=np.float16))
        assert template.dtype == np.float16 and np.isfinite(template).all()
        assert 0 <= template.min() <= template.max() <= 1


def test_template_really_excludes_own_map():
    others = {"b": np.eye(3, dtype=np.float16), "c": np.fliplr(np.eye(3, dtype=np.float16))}
    first = {stem: t for stem, _, t in template_maps(dict(a=np.zeros((3, 3), dtype=np.float16), **others))}
    second = {stem: t for stem, _, t in template_maps(dict(a=np.ones((3, 3), dtype=np.float16), **others))}
    assert np.array_equal(first["a"], second["a"])


def test_constant_others_remain_tied():
    maps = {"a": np.eye(3, dtype=np.float16), "b": np.ones((3, 3), dtype=np.float16)}
    result = {stem: t for stem, _, t in template_maps(maps)}
    assert np.array_equal(result["a"], np.full((3, 3), .5, dtype=np.float16))
    assert result["b"][0, 0] > result["b"][0, 1]


@pytest.mark.parametrize("bad", [np.full((3, 3), np.nan), np.full((3, 3), 1.1), np.zeros((2, 2))])
def test_invalid_or_unaligned_source_is_rejected(bad):
    with pytest.raises(ValueError):
        list(template_maps(dict(a=np.zeros((3, 3)), b=bad)))


def test_one_map_cannot_form_leave_one_out_template():
    with pytest.raises(ValueError):
        list(template_maps(dict(a=np.zeros((3, 3)))))


def test_strengths_and_controls_do_not_change_loss_or_add_feature_loss():
    assert len(ARMS) == 6
    assert ARMS["attention_l0125"]["density"] == .125
    assert ARMS["attention_l05"]["density"] == .5
    assert all(v["beta"] == 0 and not v["weighted"] and not v["native"] for v in ARMS.values())
    assert all(v["density"] == .25 for k, v in ARMS.items() if not k.startswith("attention_l"))
