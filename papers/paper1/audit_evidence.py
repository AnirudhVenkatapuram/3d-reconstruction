#!/usr/bin/env python3
"""Read existing artifacts and write a paper evidence snapshot; never train or alter packs.

Run from any directory. Uses only the Python standard library. Raw metric files
must be accessible at the paths recorded in results/*_with_std.csv.
"""
import argparse
import csv
import hashlib
import json
import math
import re
import statistics
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
METRICS = ("psnr", "ssim", "lpips", "dreamsim")


def read(path):
    return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def names(data, key):
    return [Path(x).stem for x in data[key]]


def config_fields(path):
    # Never instantiate the Python objects in Nerfstudio's tagged YAML.
    text = path.read_text()
    result = {}
    for key in ("seed", "max_num_iterations", "downscale_factor", "load_3D_points",
                "random_init", "enable_collider", "cull_scale_thresh",
                "cull_alpha_thresh", "densify_grad_thresh"):
        result[key] = re.findall(r"^\s*" + key + r": (.+)$", text, re.M)
    result["camera_optimizer_mode"] = re.findall(
        r"camera_optimizer:.*?\n(?:.*\n)*?\s+mode: ([^\n]+)", text)
    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--exports", type=Path,
                    default=Path("/scratch/qzf7nj/wriva/wriva_work_exports"))
    args = ap.parse_args()
    report = {"audit_date": "2026-10-19", "packs": {}, "runs": [],
              "paired_renderer_contrasts": [], "checks": {}, "taxonomy_mismatches": []}
    raw_runs = {}
    for protocol, scene, suffix, folder in (
        ("holdout", "t02", "", "results"),
        ("reconstruction", "t02", "_train_incl", "results/train_incl"),
        ("reconstruction", "t04", "_train_incl", "results/t04_train_incl"),
    ):
        packs = {}
        for budget in (100, 90, 75):
            pack = args.exports / f"{scene}_v01_s00_input_nested_{budget}{suffix}"
            data = read(pack / "transforms.json")
            split = {key: names(data, key + "_filenames") for key in ("train", "val", "test")}
            assert all(len(v) == len(set(v)) for v in split.values()), pack
            assert not set(split["val"]) & set(split["test"]), pack
            if protocol == "holdout":
                assert not set(split["train"]) & (set(split["val"]) | set(split["test"])), pack
            else:
                assert set(split["val"]) | set(split["test"]) <= set(split["train"]), pack
            packs[budget] = split
            entry = {"path": str(pack), "split": split,
                     "hashes": {f: sha(pack / f) for f in (
                         "transforms.json", "transforms_val.json", "transforms_test.json")}}
            for rel, key in (("colmap_sfm_locked/colmap_train_only_log.json", "colmap"),
                             ("vggt_bundle/bundle_meta.json", "vggt")):
                if (pack / rel).exists():
                    log = read(pack / rel)
                    entry[key] = {k: v for k, v in log.items() if k not in (
                        "registered_names", "train_summary", "qc_hints")}
            report["packs"][pack.name] = entry
            entry["pose_exports"] = {}
            for pose in ("colmap", "vggt"):
                transform = pack / f"pose_exports/{pose}_nested_{budget}pct/transforms.json"
                if transform.exists():
                    exported = read(transform)
                    entry["pose_exports"][pose] = {
                        "path": str(transform), "sha256": sha(transform),
                        "counts": {key: len(exported.get(key + "_filenames", []))
                                   for key in ("train", "val", "test")},
                        "ply_file_path": exported.get("ply_file_path"),
                        "default_colmap_init_path_exists":
                            (transform.parent / "colmap/sparse/0").exists()}
            table_path = REPO / folder / f"paper_table_nested_{budget}pct_with_std.csv"
            with table_path.open() as stream:
                rows = list(csv.DictReader(stream))
            assert len(rows) == 6
            for row in rows:
                source = Path(row["json"])
                raw = read(source)
                per = {x["image_stem"]: x for x in raw["per_image"]}
                assert len(per) == len(raw["per_image"]) == raw["num_images"]
                assert set(per) <= set(split["test"])
                if protocol == "holdout":
                    assert set(per) == set(split["test"])
                assert raw["aggregate"]["dreamsim_type"] == "open_clip_vitb32"
                assert raw["split"] == "test"
                for metric in METRICS:
                    values = [x[metric] for x in per.values()]
                    assert all(math.isfinite(x) for x in values)
                    assert abs(statistics.mean(values) - float(row[metric])) < 2e-6
                    assert abs(statistics.pstdev(values) - float(row[metric + "_std"])) < 2e-6
                cfg = Path(raw["checkpoint"]).parent.parent / "config.yml"
                run = {"scene": scene, "protocol": protocol, "budget": budget,
                       "row": int(row["row"]), "method": row["method"],
                       "source": str(source), "source_sha256": sha(source),
                       "checkpoint": raw["checkpoint"], "step": raw["step"],
                       "config": str(cfg), "config_sha256": sha(cfg),
                       "config_fields": config_fields(cfg),
                       "scored_stems": sorted(per), "num_images": len(per),
                       "aggregate": raw["aggregate"]}
                report["runs"].append(run)
                raw_runs[(scene, protocol, budget, run["row"])] = per
        assert set(packs[75]["train"]) < set(packs[90]["train"]) < set(packs[100]["train"])
        for split_name in ("val", "test"):
            assert packs[100][split_name] == packs[90][split_name] == packs[75][split_name]
            hashes = [report["packs"][f"{scene}_v01_s00_input_nested_{b}{suffix}"]["hashes"][
                f"transforms_{split_name}.json"] for b in (100, 90, 75)]
            assert len(set(hashes)) == 1

    for budget in (100, 90, 75):
        for pose, nr, gs in (("WRIVA", 1, 2), ("COLMAP", 3, 4), ("VGGT", 5, 6)):
            a, b = (raw_runs[("t02", "holdout", budget, r)] for r in (nr, gs))
            deltas = [b[s]["dreamsim"] - a[s]["dreamsim"] for s in sorted(a)]
            report["paired_renderer_contrasts"].append({
                "budget": budget, "pose": pose, "n": len(deltas),
                "mean_splat_minus_nerf": statistics.mean(deltas),
                "std_per_view_delta": statistics.pstdev(deltas),
                "splat_lower_on_n_views": sum(x < 0 for x in deltas),
                "per_view_deltas": dict(zip(sorted(a), deltas))})

    # Existing qualitative labels lack checkpoint identities. Detect numerical
    # disagreement instead of silently attaching them to corrected holdout runs.
    mapping = {"nerfacto": 1, "splatfacto": 2, "colmap_nerf": 3,
               "colmap_splat": 4, "vggt_nerf": 5, "vggt_splat": 6}
    with (REPO / "results/failure_taxonomy_sample.tsv").open() as stream:
        for row in csv.DictReader(stream, delimiter="\t"):
            if row["protocol"] != "nested_100" or not row["pipeline"].endswith("_100pct"):
                continue
            method = row["pipeline"].removesuffix("_100pct")
            if method not in mapping:
                continue
            raw = raw_runs[("t02", "holdout", 100, mapping[method])].get(row["image_stem"])
            if raw and abs(float(row["psnr"]) - raw["psnr"]) > 1e-4:
                report["taxonomy_mismatches"].append({"pipeline": row["pipeline"],
                    "stem": row["image_stem"], "tsv_psnr": float(row["psnr"]),
                    "corrected_holdout_psnr": raw["psnr"]})

    report["checks"] = {"all_three_protocol_groups_nested": True,
        "val_test_byte_identical_within_each_group": True,
        "core_18_runs_score_identical_10_stems": True,
        "all_54_csv_means_and_population_stds_recomputed": True,
        "all_54_configs_and_source_hashes_recorded": True}
    (HERE / "evidence_audit.json").write_text(json.dumps(report, indent=2) + "\n")
    rows = ["| Budget | Pose | Mean DreamSim (Splatfacto − Nerfacto) | Splatfacto lower, views/10 |",
            "|---|---|---:|---:|"]
    rows += [f"| {x['budget']}% | {x['pose']} | {x['mean_splat_minus_nerf']:+.6f} | "
             f"{x['splat_lower_on_n_views']} |" for x in report["paired_renderer_contrasts"]]
    (HERE / "paired_contrasts.md").write_text(
        "# Paired descriptive renderer contrasts\n\n"
        "Same ten held-out images; negative values favor Splatfacto. One seed per cell.\n"
        "These are descriptive differences, not independent-scene significance tests.\n\n"
        + "\n".join(rows) + "\n")
    print(json.dumps({"checks": report["checks"],
                      "taxonomy_mismatch_count": len(report["taxonomy_mismatches"])}, indent=2))


if __name__ == "__main__":
    main()
