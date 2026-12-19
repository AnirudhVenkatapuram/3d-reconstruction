"""Plot the documented sequence-98 Nerfacto B-to-R2 target-level example."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import TwoSlopeNorm

HERE = Path(__file__).resolve().parent
DATA = HERE / "princeton98_camera_centers.csv"


def export_centers(audit):
    manifest = json.loads((audit / "protocol/manifest.json").read_text())
    scene = next(row for row in manifest["scenes"] if row["scene"] == 98)
    source = Path(scene["arms"]["C"]["pack"]) / "transforms.json"
    transforms = json.loads(source.read_text())
    scale = transforms["paper1_normalization"]["scale"]
    with (audit / "results/target_deltas.csv").open() as handle:
        deltas = {
            row["target"]: float(row["loss_delta"]) for row in csv.DictReader(handle)
            if (row["scene"], row["renderer"], row["metric"], row["first"], row["second"])
            == ("98", "nerfacto", "dreamsim", "B", "R2")
        }
    retained = set(scene["retained"])
    test = set(scene["test"])
    geometry = scene["arms"]["B"]["geometry"]["targets"]
    with DATA.open("w", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(["frame", "role", "x", "y", "z", "nearest_retained_distance", "dreamsim_improvement"])
        for frame in transforms["frames"]:
            name = frame["file_path"]
            if name in test:
                role = "target"
            elif name in scene["training_pool"]:
                role = "retained" if name in retained else "omitted"
            else:
                continue
            xyz = np.asarray(frame["transform_matrix"])[:3, 3] / scale
            distance = geometry[name]["nearest_center_reference_units"] if role == "target" else ""
            writer.writerow([Path(name).stem, role, *xyz, distance, deltas.get(Path(name).stem, "")])


def plot():
    with DATA.open() as handle:
        rows = list(csv.DictReader(handle))
    roles = np.asarray([row["role"] for row in rows])
    centers = np.asarray([[float(row[axis]) for axis in ("x", "y", "z")] for row in rows])
    training = centers[roles != "target"]
    midpoint = training.mean(axis=0)
    _, _, axes = np.linalg.svd(training - midpoint, full_matrices=False)
    basis = axes[:2].copy()
    for axis in basis:
        axis *= np.sign(axis[np.argmax(np.abs(axis))])
    projected = (centers - midpoint) @ basis.T
    target_rows = [row for row in rows if row["role"] == "target"]
    distance = np.asarray([float(row["nearest_retained_distance"]) for row in target_rows])
    improvement = np.asarray([float(row["dreamsim_improvement"]) for row in target_rows])
    assert (sum(roles == "retained"), sum(roles == "omitted"), len(improvement)) == (257, 14, 31)
    assert sum(improvement > 0) == 7 and round(improvement.mean(), 4) == 0.0176
    # Verify the manifest distances against all three camera coordinates.
    separation = centers[roles == "target", None, :] - centers[None, roles == "retained", :]
    assert np.allclose(distance, np.linalg.norm(separation, axis=2).min(axis=1))

    plt.rcParams.update({"font.size": 9, "pdf.fonttype": 42, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.labelcolor": "#242735"})
    fig, (camera, effect) = plt.subplots(1, 2, figsize=(8.4, 3.55), layout="constrained")
    fig.get_layout_engine().set(w_pad=0.09)
    cmap = "RdBu"
    norm = TwoSlopeNorm(vmin=-0.08, vcenter=0, vmax=0.52)
    camera.scatter(*projected[roles == "retained"].T, s=14, color="#939dac", alpha=0.55,
                   linewidths=0, label="Retained training (257)")
    camera.scatter(*projected[roles == "omitted"].T, s=24, color="#62418e", marker="x",
                   linewidths=1.05, label="Omitted training (14)")
    targets = camera.scatter(*projected[roles == "target"].T, s=25, c=improvement, cmap=cmap,
                             norm=norm, edgecolors="#31333d", linewidths=0.45, zorder=3)
    camera.set(xlabel="Camera-center PC1 (reference units)",
               ylabel="Camera-center PC2 (reference units)", aspect="equal", adjustable="datalim")
    camera.legend(loc="lower center", bbox_to_anchor=(0.53, 0.99), frameon=False, ncol=2, fontsize=8)
    camera.set_title("A  Reference camera centers", loc="left", pad=23, fontweight="semibold")
    effect.axhline(0, color="#7b8493", lw=0.85, zorder=0)
    effect.axhline(improvement.mean(), color="#28566e", lw=1.1, linestyle="--",
                   label=f"Mean +{improvement.mean():.4f}", zorder=1)
    effect.scatter(distance, improvement, s=28, c=improvement, cmap=cmap, norm=norm,
                   edgecolors="#31333d", linewidths=0.45, zorder=3)
    effect.set(xlabel="Distance to nearest retained camera (reference units)",
               ylabel="DreamSim improvement")
    effect.set_title("B  Target-level effect", loc="left", fontweight="semibold")
    effect.legend(loc="upper left", frameon=False, fontsize=8, title="7 of 31 targets improve", title_fontsize=8)
    colorbar = fig.colorbar(targets, ax=camera, orientation="horizontal", pad=0.12, shrink=0.87,
                            aspect=25, ticks=[-0.08, 0, 0.25, 0.5])
    colorbar.set_label("Target DreamSim improvement")
    fig.savefig(HERE / "princeton98_target_coverage.pdf")
    fig.savefig(HERE / "princeton98_target_coverage.png", dpi=180)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--export-from", type=Path, help="Export inputs from the completed reviewer audit")
    args = parser.parse_args()
    if args.export_from:
        export_centers(args.export_from)
    plot()
