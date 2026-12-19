"""Compare retained and R2 training-camera positions in the same projection per capture."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent


def export(replication, t04, random):
    manifest = json.loads((replication / "manifest.json").read_text())
    specs = []
    for scene in manifest["scenes"]:
        b, c, r2 = (scene["arms"][arm] for arm in ("B", "C", "R2"))
        specs.append((f'Princeton365 {scene["scene"]}', Path(c["pack"]), set(b["training"]), set(r2["training"])))
    pilot = json.loads((t04 / "pilot_manifest.json").read_text())
    b = json.loads((t04 / "pack_B/transforms.json").read_text())
    r2 = json.loads((random / "pack_R2/transforms.json").read_text())
    specs.insert(0, ("WRIVA t04", Path(pilot["arms"]["C"]["pack"]), set(b["train_filenames"]), set(r2["train_filenames"])))
    with (HERE / "support_geometry_inputs.csv").open("w", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(("capture", "identity", "x", "y", "z", "retained", "random", "target"))
        for capture, c, kept, drawn in specs:
            frames = json.loads((c / "transforms.json").read_text())
            train, targets = map(set, (frames["train_filenames"], frames["test_filenames"]))
            assert kept <= train and drawn <= train and len(kept) == len(drawn)
            for frame in frames["frames"]:
                name = frame["file_path"]
                if name not in train | targets:
                    continue
                point = np.asarray(frame["transform_matrix"])[:3, 3]
                writer.writerow((capture, Path(name).stem, *point, int(name in kept), int(name in drawn), int(name in targets)))


def plot():
    with (HERE / "support_geometry_inputs.csv").open() as handle:
        rows = list(csv.DictReader(handle))
    plt.rcParams.update({"pdf.fonttype": 42, "font.size": 9})
    fig, axes = plt.subplots(2, 4, figsize=(9.4, 4.15), layout="constrained")
    for col, capture in enumerate(("WRIVA t04", "Princeton365 35", "Princeton365 131", "Princeton365 98")):
        items = [r for r in rows if r["capture"] == capture]
        target = np.array([r["target"] == "1" for r in items])
        centers = np.array([[float(r[k]) for k in ("x", "y", "z")] for r in items])
        centered = centers - centers[~target].mean(0)
        _, _, v = np.linalg.svd(centered[~target], full_matrices=False)
        coords = centered @ v[:2].T
        lo, hi = coords.min(0), coords.max(0)
        pad = .085 * (hi - lo).max()
        for row, arm, color in ((0, "retained", "#345d93"), (1, "random", "#16806e")):
            chosen = np.array([r[arm] == "1" for r in items])
            ax = axes[row, col]
            ax.scatter(*coords[~target & ~chosen].T, s=8, color="#d4d9df", zorder=1)
            ax.scatter(*coords[chosen].T, s=9, color=color, alpha=.73, zorder=2)
            ax.scatter(*coords[target].T, s=12, facecolors="none", edgecolors="#383d48", linewidth=.6, zorder=3)
            ax.set(xlim=(lo[0]-pad, hi[0]+pad), ylim=(lo[1]-pad, hi[1]+pad), xticks=[], yticks=[], aspect="equal")
            if row == 0:
                ax.set_title(capture, weight="semibold", fontsize=9)
            if col == 0:
                ax.set_ylabel("Retained" if row == 0 else "Random draw R2")
    fig.savefig(HERE / "support_geometry.png", dpi=190)
    fig.savefig(HERE / "support_geometry.pdf")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--export-from", type=Path, nargs=3, metavar=("REPLICATION", "T04", "RANDOM"))
    arg = parser.parse_args().export_from
    if arg:
        export(*arg)
    plot()
