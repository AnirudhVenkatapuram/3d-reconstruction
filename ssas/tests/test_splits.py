import json
from pathlib import Path

from ssas.wriva.splits import build_splits


def test_overlap_split(tmp_path):
    pack = tmp_path / "pack"
    pack.mkdir()
    frames = [
        {"file_path": f"images/img_{i:03d}.jpg", "wriva_type": "ground"}
        for i in range(20)
    ]
    (pack / "transforms.json").write_text(
        json.dumps({"frames": frames}) + "\n", encoding="utf-8"
    )
    m = build_splits(pack, "overlap", val_fraction=0.05)
    assert m["counts"]["train"] > 0
    assert m["counts"]["test"] > 0
    assert (pack / "split_manifest_ssas.json").is_file()
