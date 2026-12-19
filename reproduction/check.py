#!/usr/bin/env python3
"""Rebuild published numerical tables in a temporary directory and verify equality."""
from collections import defaultdict
import csv
from math import dist, isclose
from pathlib import Path
from statistics import mean, median
import shutil
import subprocess
import sys
import tempfile

from run import MANIFEST, camera_pack

ROOT = Path(__file__).resolve().parents[1]
TABLES = ("paired_summary.csv", "per_target_deltas.csv", "absolute_scores.csv", "dreamsim_full_support.csv")


def check_distance_groups(evidence):
    groups = {}
    for name, capture in MANIFEST["captures"].items():
        if not name.startswith("princeton365-"):
            continue
        sid = name.rsplit("-", 1)[-1]
        _, pack = camera_pack(capture, "B")
        points = {f["file_path"]: tuple(row[3] for row in f["transform_matrix"][:3]) for f in pack["frames"]}
        order = sorted(pack["test_filenames"],
                       key=lambda t: (min(dist(points[t], points[n]) for n in pack["train_filenames"]), t))
        groups[sid] = {Path(t).stem: ("near", "middle", "far")[3*i//len(order)] for i,t in enumerate(order)}

    grouped = defaultdict(lambda: defaultdict(list))
    with (evidence / "per_target_deltas.csv").open() as handle:
        for row in csv.DictReader(handle):
            if row["first"] != "B" or row["second"] not in ("R1", "R2", "R3") or not row["capture"].startswith("Princeton365 "):
                continue
            sid = row["capture"].rsplit(" ", 1)[-1]
            target = row["target"]
            key = (sid,row["renderer"],row["metric"],groups[sid][target])
            grouped[key][target].append(float(row["improvement"]))
    gains = {}
    with (evidence / "distance_stratification.csv").open() as handle:
        for row in csv.DictReader(handle):
            key = tuple(row[k] for k in ("scene","renderer","metric","retained_distance_tertile"))
            targets = grouped[key]
            assert all(len(draws) == 3 for draws in targets.values())
            deltas = [mean(draws) for draws in targets.values()]
            assert len(deltas) == int(row["targets"])
            assert sum(v>0 for v in deltas) == int(row["targets_favoring_random_on_average"])
            assert isclose(mean(deltas),float(row["mean"]),abs_tol=1e-12)
            assert isclose(median(deltas),float(row["median"]),abs_tol=1e-12)
            gains[key] = mean(deltas)
    far = [key for key in gains if key[-1] == "far"]
    assert set(gains) == set(grouped) and len(far) == 24
    assert all(all(gains[key] > gains[key[:-1]+(other,)] for other in ("near","middle")) for key in far)
    print(f"Verified distance stratification from camera packs and scores. Farthest third leads in {len(far)}/{len(far)}.")


def check_query_alignment(evidence):
    groups = defaultdict(list)
    with (evidence / "query_alignment_targets.csv").open() as handle:
        for row in csv.DictReader(handle):
            groups[row["scene"],row["renderer"],row["metric"]].append(row)
    with (evidence / "query_alignment_sensitivity.csv").open() as handle:
        for row in csv.DictReader(handle):
            data = groups.pop((row["scene"],row["renderer"],row["metric"]))
            assert len(data) == len({r["target"] for r in data}) == int(row["targets"])
            for key in ("archived_A","remapped_A","reference_B","remap_gain"):
                assert isclose(mean(float(r[key]) for r in data),float(row[key]),abs_tol=1e-12)
            gains = [float(r["remap_gain"]) for r in data]
            assert isclose(median(gains),float(row["median_remap_gain"]),abs_tol=1e-12)
            assert sum(g>0 for g in gains) == int(row["improved_targets"])
    assert not groups
    print("Verified the fixed-checkpoint query-alignment summaries.")


def main():
    with tempfile.TemporaryDirectory(prefix="paper1-reproduction-") as tmp:
        evidence = Path(tmp) / "evidence"
        shutil.copytree(ROOT / "evidence", evidence)
        subprocess.run([sys.executable, str(evidence / "summarize.py")], check=True)
        for file in TABLES:
            if (evidence / file).read_bytes() != (ROOT / "evidence" / file).read_bytes():
                raise SystemExit(f"Regenerated table differs: {file}")
        check_distance_groups(evidence)
        check_query_alignment(evidence)
        supplementary = subprocess.check_output([sys.executable, str(evidence / "render_supplement_tables.py")])
        if supplementary != (ROOT / "paper/supplement_tables.md").read_bytes():
            raise SystemExit("Regenerated supplement table source differs")
    subprocess.run([sys.executable, str(ROOT / "reproduction/run.py"), "verify"], check=True)
    print("Verified numerical tables and supplement source against the published files.")


if __name__ == "__main__":
    main()
