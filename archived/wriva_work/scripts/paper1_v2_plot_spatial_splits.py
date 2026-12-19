#!/usr/bin/env python3
"""Plot reference camera support for fixed targets and nested spatial budgets."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from paper1_v2_build_spatial_splits import center, reference_geometry_frames


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--split-root", type=Path, default=Path("/scratch/qzf7nj/wriva/paper1_v2/splits"))
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    fig, axes = plt.subplots(2, 3, figsize=(13, 8))
    for row, scene in enumerate(("t02", "t04")):
        m = json.loads((a.split_root / scene / "master_split.json").read_text())
        d = json.loads((Path(m["source_pack"]) / "transforms.json").read_text())
        cameras = {f["file_path"]: center(f) for f in reference_geometry_frames(d)}
        pool = m["training_subsets"]["100"]
        n75 = len(m["training_subsets"]["75"])
        variants = [(pool, "100% non-evaluation pool"), (m["training_subsets"]["75"], "75% spatial subset"), (pool[:n75], "75% prefix on same pool (control)")]
        for col, (selected, title) in enumerate(variants):
            ax = axes[row, col]
            def dots(names, **kwargs):
                ax.scatter([cameras[n][0] for n in names], [cameras[n][1] for n in names], **kwargs)
            dots(pool, c="#c8c8c8", s=16, label="Unselected pool")
            dots(selected, c="#2171b5", s=18, label="Selected pool")
            dots(m["val_filenames"], facecolors="none", edgecolors="#f28e2b", s=45, marker="s", label="Fixed validation")
            dots(m["test_filenames"], c="#111111", s=70, marker="*", label="Fixed scoring views")
            ax.set_title(f"{scene}: {title}\n{len(selected)} pool + {len(m['val_filenames']) + len(m['test_filenames'])} fixed evaluation images")
            ax.set_xlabel("WRIVA reference x (m)")
            ax.set_ylabel("WRIVA reference y (m)")
            ax.set_aspect("equal", adjustable="box")
            ax.grid(alpha=.15)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, ncol=4, loc="lower center", bbox_to_anchor=(.5, .005), frameon=False)
    fig.suptitle("Frozen spatial master splits; reconstruction includes all fixed evaluation images in training", y=.995)
    fig.tight_layout(rect=(0, .05, 1, .96))
    a.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(a.output.with_suffix(".png"), dpi=180)
    fig.savefig(a.output.with_suffix(".pdf"))


if __name__ == "__main__":
    main()
