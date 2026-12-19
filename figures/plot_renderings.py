"""Build the qualitative panel from the original hashed seed-42 PNG pairs."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

HERE = Path(__file__).resolve().parent


def load_cases():
    with (HERE.parent / "evidence/per_target_deltas.csv").open() as handle:
        rows = [r for r in csv.DictReader(handle)
                if r["seed"] == "42" and r["renderer"] == "nerfacto" and r["metric"] == "dreamsim"]

    def effects(capture, first, second):
        return {r["target"]: float(r["improvement"]) for r in rows
                if (r["capture"], r["first"], r["second"]) == (capture, first, second)}

    t04 = effects("WRIVA t04", "B", "R2")
    order = sorted(t04, key=lambda target:(t04[target], target))
    strong = order[3 * (len(order) - 1) // 4]
    poses = effects("Princeton365 131", "A", "B")
    subset = effects("Princeton365 131", "B", "R2")
    eligible = sorted((n for n in poses if poses[n] > max(0, subset[n])), key=lambda n:(poses[n], n))
    pose = eligible[len(eligible) // 2]
    with (HERE / "princeton98_camera_centers.csv").open() as handle:
        distant = max((r for r in csv.DictReader(handle) if r["role"] == "target"),
                      key=lambda r: float(r["nearest_retained_distance"]))["frame"]
    gains = effects("Princeton365 98", "B", "R2")
    negative = min(gains, key=gains.get)
    return [("WRIVA t04", strong, "Support gain"),
            ("Princeton365 131", pose, "Pose gain"),
            ("Princeton365 98", distant, "Farthest target"),
            ("Princeton365 98", negative, "Support worsens")]


def verified(pairs, prefix, frame, expected):
    path = pairs / f"{prefix}_{frame}.png"
    actual = hashlib.sha256(path.read_bytes()).hexdigest()
    assert actual == expected, path
    return path


def main(replication, t04, random):
    replay = json.loads((t04 / "pilot_manifest.json").read_text())["C_reuse"]["nerfacto"]
    fig, axes = plt.subplots(4, 5, figsize=(10.1, 6.45))
    fig.subplots_adjust(left=.145, right=.99, bottom=.025, top=.94, wspace=.033, hspace=.12)
    ledger = []
    for idx, (capture, target, label) in enumerate(load_cases()):
        image_paths, losses, gt_hashes = {}, {}, set()
        for arm in ("A", "B", "R2", "C"):
            if capture == "WRIVA t04":
                source = (Path(replay["output"]) if arm == "C" else
                          random / "main/R2_nerfacto" if arm == "R2" else t04 / f"main/{arm}_nerfacto")
            else:
                source = replication / f"main/{capture.rsplit(' ', 1)[1]}_{arm}_nerfacto"
            evaluation = source / "evaluation"
            data = json.loads((evaluation / "metrics_dreamsim.json").read_text())
            metric = next(r for r in data["per_image"] if r["image_stem"] == target)
            gt_hashes.add(metric["ground_truth_sha256"])
            image_paths["Ground truth"] = verified(evaluation / "pairs", "gt", target, metric["ground_truth_sha256"])
            image_paths[arm] = verified(evaluation / "pairs", "pred", target, metric["prediction_sha256"])
            losses[arm] = float(metric["dreamsim"])
            ledger.append(dict(capture=capture, target=target, selection=label, renderer="nerfacto", seed=42, arm=arm,
                               dreamsim=losses[arm], ground_truth_sha256=metric["ground_truth_sha256"],
                               prediction_sha256=metric["prediction_sha256"]))
        assert len(gt_hashes) == 1
        for col, arm in enumerate(("Ground truth", "A", "B", "R2", "C")):
            ax = axes[idx, col]
            with Image.open(image_paths[arm]) as source:
                im = source.convert("RGB")
                im.thumbnail((420, 290), Image.Resampling.LANCZOS)
                ax.imshow(im)
            ax.axis("off")
            if idx == 0:
                title = {"A":"A · Estimated poses", "B":"B · Reference poses", "R2":"R2 · Matched count",
                         "C":"C · Full support"}.get(arm, arm)
                ax.set_title(title, fontsize=9, loc="center", fontweight="semibold", pad=8)
            if arm in losses:
                ax.text(.98, .04, f'{losses[arm]:.3f}', color="white", fontsize=7.5, ha="right", va="bottom",
                        transform=ax.transAxes, bbox=dict(fc="black", ec="none", alpha=.72, pad=2))
        axes[idx, 0].text(-.06, .5, f"{capture}\n{label}", transform=axes[idx, 0].transAxes,
                          ha="right", va="center", fontsize=8.5, linespacing=1.5)
    fig.savefig(HERE / "qualitative_renderings.png", dpi=215)
    fig.savefig(HERE / "qualitative_renderings.pdf", dpi=185)
    with (HERE.parent / "evidence/qualitative_samples.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, lineterminator="\n", fieldnames=list(ledger[0]))
        writer.writeheader()
        writer.writerows(ledger)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("replication", "t04", "random"):
        parser.add_argument(arg, type=Path)
    args = parser.parse_args()
    main(args.replication, args.t04, args.random)
