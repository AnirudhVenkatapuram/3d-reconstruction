import importlib.util
from pathlib import Path
import sys


scripts = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(scripts))
spec = importlib.util.spec_from_file_location("wriva_screen", scripts / "collect_wriva_saliency.py")
screen = importlib.util.module_from_spec(spec)
spec.loader.exec_module(screen)


def scores(value):
    return dict(aggregate=dict(dreamsim=value),
                per_image=[dict(image_stem=str(i), dreamsim=value) for i in range(5)])


def test_guidance_must_beat_disabled_control_not_just_native():
    result = screen.qualify(scores(.12), scores(.11), scores(.09), scores(.10))
    assert result["vs_native"]["pass_gate"]
    assert not result["qualified_for_confirmation"]


def test_continuation_gain_must_also_beat_frozen_model():
    assert not screen.qualify(scores(.09), scores(.12), scores(.11), scores(.10))["qualified_for_confirmation"]
    assert screen.qualify(scores(.12), scores(.11), scores(.105), scores(.10))["qualified_for_confirmation"]
