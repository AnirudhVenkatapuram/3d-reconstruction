"""Create the sequence-98 teaser from the checked qualitative-sample PNGs."""
import argparse
import csv
import hashlib
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

HERE = Path(__file__).resolve().parent
FRAME = "frame_003160"


def saved_image(cell, prefix, expected):
    path = cell / "evaluation" / "pairs" / f"{prefix}_{FRAME}.png"
    if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
        raise ValueError(f"Unexpected image hash: {path}")
    with Image.open(path) as handle:
        image = handle.convert("RGB")
    image.thumbnail((680, 460), Image.Resampling.LANCZOS)
    return image


def main(replication):
    with (HERE.parent / "evidence/qualitative_samples.csv").open() as handle:
        scores = {r["arm"]: r for r in csv.DictReader(handle) if r["capture"] == "Princeton365 98" and r["target"] == FRAME}
    paths = {a: replication / f"98_{a}_nerfacto" for a in ("B", "R2")}
    images = [saved_image(paths["B"], "gt", scores["B"]["ground_truth_sha256"])]
    images.extend(saved_image(paths[a], "pred", scores[a]["prediction_sha256"]) for a in paths)
    fig, axes = plt.subplots(1, 3, figsize=(8.6, 1.92))
    fig.subplots_adjust(left=.006, right=.994, bottom=.015, top=.82, wspace=.028)
    titles = ("Ground truth", "COLMAP-retained support · 257 views", "Random support · 257 views")
    for ax, image, title in zip(axes, images, titles):
        ax.imshow(image)
        ax.set_title(title, fontsize=9.8, weight="semibold", pad=7)
        ax.axis("off")
    for ax, arm in zip(axes[1:], paths):
        ax.text(.97, .06, f'DreamSim {float(scores[arm]["dreamsim"]):.3f}',
                transform=ax.transAxes, color="white", fontsize=8.5, ha="right", va="bottom",
                bbox=dict(fc="black", ec="none", alpha=.76, pad=2.8))
    fig.savefig(HERE / "render_teaser.pdf", dpi=210)
    fig.savefig(HERE / "render_teaser.png", dpi=200)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("replication", type=Path, help="Original Princeton365 main/ evaluation directory")
    main(parser.parse_args().replication)
