#!/usr/bin/env python3
"""Refresh draft tables from checked-in CSVs; plot using an environment with matplotlib."""
import csv
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]


def table(rows, headings):
    return "\n".join(["| " + " | ".join(headings) + " |",
                      "|" + "|".join(["---"] * len(headings)) + "|"] +
                     ["| " + " | ".join(row) + " |" for row in rows])


def load(folder, budget):
    with (REPO / folder / f"paper_table_nested_{budget}pct_with_std.csv").open() as f:
        return list(csv.DictReader(f))


def main():
    core = {b: load("results", b) for b in (100, 90, 75)}
    full = []
    for r in core[100]:
        vals = [f"{float(r[k]):.{2 if k == 'psnr' else 3}f} ± "
                f"{float(r[k + '_std']):.{2 if k == 'psnr' else 3}f}"
                for k in ("dreamsim", "psnr", "ssim", "lpips")]
        full.append([r["method"]] + vals)
    ladder = []
    for i, r in enumerate(core[100]):
        ladder.append([r["method"]] + [
            f"{float(core[b][i]['dreamsim']):.3f} ± {float(core[b][i]['dreamsim_std']):.3f}"
            for b in (100, 90, 75)])
    reduced = []
    for b in (90, 75):
        rows = [[r["method"]] + [f"{float(r[k]):.{2 if k == 'psnr' else 3}f}"
                                for k in ("dreamsim", "psnr", "ssim", "lpips")]
                for r in core[b]]
        reduced.append(f"**{b}% master training budget.**\n\n" + table(
            rows, ["Pipeline", "DreamSim ↓", "PSNR ↑", "SSIM ↑", "LPIPS ↓"]))
    altitude = []
    for b in (100, 90, 75):
        for r in load("results/t04_train_incl", b):
            support = "11/30" if r["pose_source"] == "COLMAP SfM" else "30/30"
            altitude.append([str(b) + "%", r["method"], support] + [
                f"{float(r[k]):.{2 if k == 'psnr' else 3}f}"
                for k in ("dreamsim", "psnr", "ssim", "lpips")])
    blocks = {
        "TABLE_FULL": table(full, ["Pipeline", "DreamSim ↓", "PSNR (dB) ↑", "SSIM ↑", "LPIPS ↓"]),
        "TABLE_LADDER": table(ladder, ["Pipeline", "100%", "90%", "75%"]),
        "TABLE_REDUCED": "\n\n".join(reduced),
        "TABLE_ALTITUDE": table(altitude, ["Budget", "Pipeline", "Scored/designated",
                                           "DreamSim ↓", "PSNR ↑", "SSIM ↑", "LPIPS ↓"]),
    }
    path = HERE / "draft.md"
    text = path.read_text()
    for key, value in blocks.items():
        generated = f"<!-- BEGIN GENERATED {key} -->\n{value}\n<!-- END GENERATED {key} -->"
        pattern = rf"<!-- BEGIN GENERATED {key} -->.*?<!-- END GENERATED {key} -->|<!-- {key} -->"
        text, count = re.subn(pattern, lambda _: generated, text, flags=re.S)
        assert count == 1, (key, count)
    path.write_text(text)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 10, "pdf.fonttype": 42, "ps.fonttype": 42})
    fig, ax = plt.subplots(figsize=(6.8, 3.7), constrained_layout=True)
    for j, (pose, color, marker) in enumerate((
        ("WRIVA", "#0072B2", "o"), ("COLMAP", "#D55E00", "s"), ("VGGT", "#009E73", "^"))):
        budgets = (75, 90, 100)
        y = [float(core[b][2*j+1]["dreamsim"]) - float(core[b][2*j]["dreamsim"]) for b in budgets]
        ax.plot(budgets, y, label=pose, color=color, marker=marker, linewidth=1.7)
    ax.axhline(0, color="0.4", linewidth=0.8, linestyle="--")
    ax.set(xlabel="Retained master training pool (%)",
           ylabel="Mean DreamSim: Splatfacto − Nerfacto", xticks=[75, 90, 100],
           ylim=(-0.075, 0.06))
    ax.grid(axis="y", alpha=0.18)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, ncol=3, loc="upper left")
    out = HERE / "figures"
    out.mkdir(exist_ok=True)
    for ext in ("png", "pdf", "svg"):
        fig.savefig(out / f"renderer_contrasts.{ext}", dpi=220)
    plt.close(fig)
    print("Refreshed four table blocks and renderer_contrasts.{png,pdf,svg}.")


if __name__ == "__main__":
    main()
