import importlib.util
import json
from pathlib import Path
import pytest


path = Path(__file__).resolve().parents[1] / "scripts/submit_rank_replication.py"
spec = importlib.util.spec_from_file_location("rank_replication", path)
replication = importlib.util.module_from_spec(spec)
spec.loader.exec_module(replication)


def test_camera_order_seed_cannot_masquerade_as_new_scene_training_seed(tmp_path):
    run = tmp_path / "run"
    (run / "source").mkdir(parents=True)
    base = tmp_path / "base"
    base.mkdir()
    old = tmp_path / "old_initialization.json"
    old.write_text(json.dumps(dict(seed=42, parameters_sha256=dict(means="same-geometry"))))
    (base / "initialization.json").write_text(json.dumps(dict(seed=43,
        parameters_sha256=dict(means="same-geometry"))))
    (run / "spec.json").write_text(json.dumps(dict(source_sha256={}, base_output=str(base),
        seed42_initialization=str(old))))
    with pytest.raises(RuntimeError, match="newly trained Gaussian initialization"):
        replication.launch_continuation(run)
