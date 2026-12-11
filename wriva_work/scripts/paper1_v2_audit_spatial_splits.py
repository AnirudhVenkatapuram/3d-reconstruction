#!/usr/bin/env python3
"""Audit v2 split packs, including exact RGB identity and recreation/holdout overlap."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

from paper1_v2_build_spatial_splits import BUDGETS, digest, fps_order, identity, reference_geometry_frames, write_json


def audit(root: Path) -> dict:
    master_path = root / "master_split.json"
    m = json.loads(master_path.read_text())
    source = Path(m["source_pack"])
    assert digest(source / "transforms.json") == m["source_transforms_sha256"], "Source transforms changed"
    source_data = json.loads((source / "transforms.json").read_text())
    frames = sorted(source_data["frames"], key=identity)
    reference_frames = reference_geometry_frames(source_data)
    by_name = {f["file_path"]: f for f in frames}
    evals = set(m["test_filenames"]) | set(m["val_filenames"])
    assert not set(m["test_filenames"]) & set(m["val_filenames"])
    test_order, _ = fps_order(reference_frames)
    assert {reference_frames[i]["file_path"] for i in test_order[:len(m["test_filenames"]) ]} == set(m["test_filenames"])
    after_test = [f for f in reference_frames if f["file_path"] not in set(m["test_filenames"])]
    val_order, _ = fps_order(after_test)
    assert {after_test[i]["file_path"] for i in val_order[:len(m["val_filenames"])]} == set(m["val_filenames"])
    pool = [f for f in reference_frames if f["file_path"] not in evals]
    ordering, _ = fps_order(pool)
    assert [pool[i]["file_path"] for i in ordering] == m["pool_fps_order"], "FPS selection changed"
    s100, s90, s75 = (set(m["training_subsets"][str(b)]) for b in BUDGETS)
    assert s75 < s90 < s100
    assert s100 | evals == set(by_name)
    assert not s100 & evals
    for f in frames:
        assert digest(source / f["file_path"]) == m["image_sha256"][identity(f)], f"Image changed: {identity(f)}"
    records = []
    for track in ("reconstruction", "heldout"):
        for budget in BUDGETS:
            p = root / track / str(budget)
            manifest = json.loads((p / "split_manifest_paper1_v2.json").read_text())
            d = json.loads((p / "transforms.json").read_text())
            assert digest(master_path) == manifest["master_split_sha256"]
            assert digest(p / "transforms.json") == manifest["transforms_sha256"]
            assert d["test_filenames"] == m["test_filenames"]
            assert d["val_filenames"] == m["val_filenames"]
            selected = set(m["training_subsets"][str(budget)])
            assert len(selected) == math.ceil(len(pool) * budget / 100)
            train = selected | evals if track == "reconstruction" else selected
            assert set(d["train_filenames"]) == train
            assert set(f["file_path"] for f in d["frames"]) == selected | evals
            assert set(manifest["calibration_filenames"]) == selected | evals
            assert manifest["renderer_train_count"] == len(train)
            assert manifest["budget_selected_count"] == len(selected)
            assert manifest["scored_views_in_renderer_training"] == (track == "reconstruction")
            assert bool(set(d["train_filenames"]) & set(d["test_filenames"])) == (track == "reconstruction")
            for label, filenames in (("train", train), ("val", set(m["val_filenames"])), ("test", set(m["test_filenames"]))):
                split = json.loads((p / f"transforms_{label}.json").read_text())
                assert set(f["file_path"] for f in split["frames"]) == filenames
            for f in d["frames"]:
                assert f == by_name[f["file_path"]], "Reference camera/pixels changed"
                assert digest(p / f["file_path"]) == m["image_sha256"][identity(f)]
            records.append({"track": track, "budget": budget, "pool_selected": len(selected), "renderer_train": len(train), "score_count": len(m["test_filenames"]), "passed": True})
    return {"scene": m["scene_id"], "master_sha256": digest(master_path), "all_checks_passed": True, "checks": records}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root", type=Path)
    ap.add_argument("--output", type=Path)
    args = ap.parse_args()
    result = audit(args.root)
    if args.output:
        write_json(args.output, result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
