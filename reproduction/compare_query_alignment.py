"""Compare archived and remapped-query scores at fixed A checkpoints."""
import argparse
import csv
import json
import math
from pathlib import Path
from statistics import mean, median

METRICS = {"dreamsim": -1, "psnr": 1, "ssim": 1, "lpips": -1}


def read(path):
    return json.loads(path.read_text())


def write(path, rows):
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def compare(archived, remapped, output):
    summary, per_target = [], []
    for scene in (35, 131, 98):
        for renderer in ("nerfacto", "splatfacto"):
            cell = f"{scene}_{renderer}"
            orig = read(archived / f"{scene}_A_{renderer}/evaluation/metrics_dreamsim.json")
            alt = read(remapped / f"alt-{cell}/metrics_dreamsim.json")
            ref = read(archived / f"{scene}_B_{renderer}/evaluation/metrics_dreamsim.json")
            assert Path(orig["checkpoint"]).resolve() == Path(alt["checkpoint"]).resolve()
            assert orig["step"] == alt["step"] == ref["step"] == 29999
            assert orig["config_sha256"] == alt["config_sha256"]
            assert orig["metric_protocol"] == alt["metric_protocol"] == ref["metric_protocol"]
            weight = "parameter_sha256"
            assert orig["dreamsim_source"][weight] == alt["dreamsim_source"][weight] == ref["dreamsim_source"][weight]
            before, after, corrected = [{row["image_stem"]: row for row in payload["per_image"]} for payload in (orig, alt, ref)]
            assert set(before) == set(after) == set(corrected)
            for target in sorted(before):
                a, o, b = (rows[target] for rows in (before, after, corrected))
                for k in ("source_sha256", "ground_truth_sha256"):
                    assert a[k] == o[k] == b[k]
                for metric, sign in METRICS.items():
                    x, y, z = (float(values[metric]) for values in (a, o, b))
                    assert all(math.isfinite(v) for v in (x, y, z))
                    per_target.append(dict(scene=scene, renderer=renderer, metric=metric, target=target,
                                           archived_A=x, remapped_A=y, reference_B=z, remap_gain=sign*(y-x)))
            for metric, sign in METRICS.items():
                rows = [x for x in per_target if (x["scene"],x["renderer"],x["metric"]) == (scene,renderer,metric)]
                a, q, b = [mean(x[key] for x in rows) for key in ("archived_A","remapped_A","reference_B")]
                gains = [x["remap_gain"] for x in rows]
                summary.append(dict(scene=scene, renderer=renderer, metric=metric, archived_A=a, remapped_A=q,
                                    reference_B=b, remap_gain=mean(gains), median_remap_gain=median(gains),
                                    improved_targets=sum(v>0 for v in gains), targets=len(gains),
                                    remaining_pose_gain=sign*(b-q)))
    output.mkdir(parents=True, exist_ok=True)
    write(output / "query_alignment_sensitivity.csv", summary)
    write(output / "query_alignment_targets.csv", per_target)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("archived","remapped","output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    compare(args.archived, args.remapped, args.output)
