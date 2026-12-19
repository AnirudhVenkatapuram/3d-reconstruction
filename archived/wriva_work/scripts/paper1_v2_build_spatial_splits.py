#!/usr/bin/env python3
"""Create immutable, geometry-distributed Paper 1 v2 packs (standard library only).

One master assigns 10% score, 5% validation, 85% non-evaluation pool.
The 100/90/75 labels budget ONLY that last pool. Reconstruction always adds
all score/validation images to renderer training; heldout never does. Both
tracks make score imagery available to calibration (target-assisted calibration).
This does not implement strict training-only calibration or target localization.

Run on the canonical undistorted source pack, before COLMAP/VGGT calibration.
Farthest-point selection uses WRIVA reference cameras, never method outputs.
An existing nonempty output directory is refused to protect provenance.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import statistics
from pathlib import Path

VERSION = "paper1_v2_spatial_fps_1"
BUDGETS = (100, 90, 75)


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path: Path, data: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n")


def identity(frame: dict) -> str:
    return Path(frame["file_path"]).name


def center(frame: dict) -> list[float]:
    return [float(row[3]) for row in frame["transform_matrix"][:3]]


def reference_geometry_frames(data: dict) -> list[dict]:
    """Undo a known canonical similarity scale so coverage remains in meters."""
    frames = copy.deepcopy(data["frames"])
    norm = data.get("paper1_normalization")
    if norm:
        if norm.get("orientation") != "original_WRIVA_axes" or float(norm["scale"]) <= 0:
            raise ValueError("Unsupported canonical camera normalization")
        for f in frames:
            for axis in range(3):
                f["transform_matrix"][axis][3] = float(f["transform_matrix"][axis][3]) / float(norm["scale"]) + float(norm["center"][axis])
    return sorted(frames, key=identity)


def center_distance(a: dict, b: dict) -> float:
    return math.dist(center(a), center(b))


def rotation_angle(a: dict, b: dict) -> float:
    # trace(Ra^T Rb) = Frobenius inner product, with full orientation (incl. roll).
    ra, rb = a["transform_matrix"], b["transform_matrix"]
    trace = sum(float(ra[i][j]) * float(rb[i][j]) for i in range(3) for j in range(3))
    return math.acos(max(-1.0, min(1.0, (trace - 1.0) / 2.0)))


def geometry(frames: list[dict]) -> tuple[list[list[float]], float]:
    n = len(frames)
    diameter = max((center_distance(a, b) for i, a in enumerate(frames) for b in frames[i + 1 :]), default=0.0)
    scale = diameter if diameter > 1e-12 else 1.0
    distances = [[0.0] * n for _ in range(n)]
    for i, a in enumerate(frames):
        for j in range(i):
            d = math.sqrt((center_distance(a, frames[j]) / scale) ** 2 + (rotation_angle(a, frames[j]) / math.pi) ** 2)
            distances[i][j] = distances[j][i] = d
    return distances, diameter


def fps_order(frames: list[dict]) -> tuple[list[int], float]:
    """Anchor farthest from mean center; then maximize nearest selected distance.

    Frames must be sorted by identity. Python's first maximum gives the
    lexicographically first identity on exact ties. No RNG or hidden seed.
    """
    if not frames:
        raise ValueError("Cannot sample an empty pool")
    distances, diameter = geometry(frames)
    mean = [statistics.mean(center(f)[axis] for f in frames) for axis in range(3)]
    first = max(range(len(frames)), key=lambda i: math.dist(center(frames[i]), mean))
    selected = [first]
    remaining = set(range(len(frames))) - {first}
    nearest = distances[first].copy()
    while remaining:
        nxt = max(sorted(remaining), key=lambda i: nearest[i])
        selected.append(nxt)
        remaining.remove(nxt)
        for i in remaining:
            nearest[i] = min(nearest[i], distances[nxt][i])
    return selected, diameter


def coverage(pool: list[dict], selected: list[dict]) -> dict:
    if not selected:
        raise ValueError("No selected cameras")
    _, diameter = geometry(pool)
    scale = diameter if diameter > 1e-12 else 1.0
    combined, positions, angles = [], [], []
    for frame in pool:
        positions.append(min(center_distance(frame, b) for b in selected))
        angles.append(min(rotation_angle(frame, b) for b in selected) * 180.0 / math.pi)
        combined.append(min(math.sqrt((center_distance(frame, b) / scale) ** 2 + (rotation_angle(frame, b) / math.pi) ** 2) for b in selected))
    def summary(values: list[float]) -> dict:
        return {"mean": statistics.mean(values), "max": max(values)}
    def spans(frames: list[dict]) -> list[float]:
        return [max(center(f)[a] for f in frames) - min(center(f)[a] for f in frames) for a in range(3)]
    return {"reference_count": len(pool), "selected_count": len(selected), "reference_center_diameter_m": diameter,
            "reference_axis_span_m": spans(pool), "selected_axis_span_m": spans(selected),
            "nearest_position_m": summary(positions), "nearest_orientation_deg": summary(angles),
            "nearest_combined_geometry_distance": summary(combined)}


def build(source: Path, output: Path, scene: str, test_fraction: float = .1, val_fraction: float = .05) -> dict:
    source = source.resolve()
    if output.exists() and any(output.iterdir()):
        raise ValueError(f"Refusing existing nonempty output: {output}")
    data = json.loads((source / "transforms.json").read_text())
    frames = sorted(data["frames"], key=identity)
    reference_frames = reference_geometry_frames(data)
    reference_by_name = {identity(f): f for f in reference_frames}
    if len(frames) < 20:
        raise ValueError("At least 20 frames required for the prescribed 10%/5% master")
    names = [identity(f) for f in frames]
    if len(set(names)) != len(names):
        raise ValueError("Duplicate image identities")
    if not 0 < test_fraction < 1 or not 0 < val_fraction < 1 or test_fraction + val_fraction >= 1:
        raise ValueError("Invalid split fractions")
    image_hashes = {}
    for f in frames:
        if Path(f["file_path"]).is_absolute() or ".." in Path(f["file_path"]).parts:
            raise ValueError("Expected relative image paths within source pack")
        image_hashes[identity(f)] = digest(source / f["file_path"])
        # Source camera rotations should be rigid. Reject bad export conventions.
        r = f["transform_matrix"]
        for a in range(3):
            for b in range(3):
                dot = sum(float(r[j][a]) * float(r[j][b]) for j in range(3))
                if abs(dot - float(a == b)) > 1e-4:
                    raise ValueError(f"Non-orthonormal rotation for {identity(f)}")
    ntest, nval = max(1, math.floor(len(frames) * test_fraction)), max(1, math.floor(len(frames) * val_fraction))
    all_order, _ = fps_order(reference_frames)
    test = sorted((frames[i] for i in all_order[:ntest]), key=identity)
    after_test = [f for f in frames if identity(f) not in {identity(x) for x in test}]
    val_order, _ = fps_order([reference_by_name[identity(f)] for f in after_test])
    val = sorted((after_test[i] for i in val_order[:nval]), key=identity)
    eval_names = {identity(f) for f in test + val}
    pool = [f for f in frames if identity(f) not in eval_names]
    reference_pool = [reference_by_name[identity(f)] for f in pool]
    pool_order, diameter = fps_order(reference_pool)
    ordered_pool = [pool[i] for i in pool_order]
    subsets = {str(b): sorted(ordered_pool[:math.ceil(len(pool) * b / 100)], key=identity) for b in BUDGETS}
    source_preprocess = source / "canonical_manifest.json"
    master = {"protocol_version": VERSION, "scene_id": scene, "source_pack": str(source),
              "source_transforms_sha256": digest(source / "transforms.json"),
              "reference_geometry": "WRIVA axes and metric units; inverse frozen canonical center/scale if present",
              "source_preprocess_manifest": str(source_preprocess) if source_preprocess.exists() else None,
              "source_preprocess_sha256": digest(source_preprocess) if source_preprocess.exists() else None,
              "calibration_protocol": "target_assisted: subset non-eval pool plus ALL fixed validation/scoring views",
              "split_rule": "FPS(test on all), FPS(validation on remainder), FPS-order(training pool)",
              "distance": "sqrt((center Euclidean distance / pool center diameter)^2 + (SO(3) angle / pi)^2)",
              "anchor": "farthest center from pool mean center", "tie_break": "lexicographic image filename (exact floating-point ties)",
              "pool_diameter_m": diameter, "budget_denominator": "non-evaluation training pool only",
              "rounding": "ceil(pool_count * percentage / 100)",
              "counts": {"all": len(frames), "pool": len(pool), "validation": len(val), "scored": len(test)},
              "test_filenames": [f["file_path"] for f in test], "val_filenames": [f["file_path"] for f in val],
              "pool_fps_order": [f["file_path"] for f in ordered_pool],
              "training_subsets": {b: [f["file_path"] for f in fs] for b, fs in subsets.items()},
              "image_sha256": image_hashes,
              "coverage": {b: coverage(reference_pool, [reference_by_name[identity(f)] for f in fs]) for b, fs in subsets.items()},
              "prefix_control_coverage": {str(b): coverage(reference_pool, reference_pool[:math.ceil(len(pool) * b / 100)]) for b in BUDGETS}}
    output.mkdir(parents=True, exist_ok=True)
    write_json(output / "master_split.json", master)
    base = {k: v for k, v in data.items() if k not in {"frames", "train_filenames", "val_filenames", "test_filenames", "ply_file_path"}}
    packs = []
    for track in ("reconstruction", "heldout"):
        for budget in BUDGETS:
            selected = subsets[str(budget)]
            train = sorted(selected + (val + test if track == "reconstruction" else []), key=identity)
            # All calibration methods use identical identities. Heldout controls
            # renderer fitting, while calibration remains target-assisted.
            union = sorted(selected + val + test, key=identity)
            pack = output / track / str(budget)
            pack.mkdir(parents=True)
            for frame in union:
                target = pack / frame["file_path"]
                target.parent.mkdir(parents=True, exist_ok=True)
                target.symlink_to(source / frame["file_path"])
            merged = dict(base, frames=union,
                          train_filenames=[f["file_path"] for f in train],
                          val_filenames=[f["file_path"] for f in val],
                          test_filenames=[f["file_path"] for f in test])
            write_json(pack / "transforms.json", merged)
            for label, fs in (("train", train), ("val", val), ("test", test)):
                write_json(pack / f"transforms_{label}.json", dict(base, frames=fs))
            manifest = {"protocol_version": VERSION, "scene_id": scene, "track": track,
                        "budget_percent": budget, "budget_pool_count": len(pool), "budget_selected_count": len(selected),
                        "renderer_train_count": len(train), "validation_count": len(val), "scored_count": len(test),
                        "scored_views_in_renderer_training": track == "reconstruction",
                        "calibration_count": len(union), "calibration_filenames": [f["file_path"] for f in union],
                        "calibration_protocol": master["calibration_protocol"],
                        "master_split": str((output / "master_split.json").resolve()),
                        "master_split_sha256": digest(output / "master_split.json"),
                        "transforms_sha256": digest(pack / "transforms.json"),
                        "reference_pixel_policy": "shared source assets; renderer must not undistort/resize per method",
                        "training_filenames": merged["train_filenames"], "validation_filenames": merged["val_filenames"],
                        "scoring_filenames": merged["test_filenames"], "coverage": master["coverage"][str(budget)]}
            write_json(pack / "split_manifest_paper1_v2.json", manifest)
            packs.append({"scene": scene, "track": track, "budget": budget, "path": str(pack.resolve()),
                          "train_count": len(train), "calibration_count": len(union), "score_count": len(test)})
    write_json(output / "pack_index.json", packs)
    return {"master": str((output / "master_split.json").resolve()), "packs": packs}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--source-pack", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--scene-id", required=True)
    args = ap.parse_args()
    print(json.dumps(build(args.source_pack, args.out, args.scene_id), indent=2))


if __name__ == "__main__":
    main()
