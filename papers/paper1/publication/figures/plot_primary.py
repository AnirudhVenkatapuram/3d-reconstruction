"""Draw the two interventions and the full DreamSim contrast ranges."""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch, Rectangle
import numpy as np

HERE = Path(__file__).resolve().parent
COLORS = ["#b75a42", "#3466a0", "#16806e"]
plt.rcParams.update({"font.size": 9, "pdf.fonttype": 42, "axes.spines.top": False, "axes.spines.right": False})


def save(fig, name):
    fig.savefig(HERE / (name + ".pdf"))
    fig.savefig(HERE / (name + ".png"), dpi=200)
    plt.close(fig)


def draw_protocol():
    fig, ax = plt.subplots(figsize=(8.1, 3.38))
    fig.subplots_adjust(0.015, 0.02, 0.985, 0.98)
    ax.set(xlim=(0, 12), ylim=(0, 5.1))
    ax.axis("off")
    retained = np.array([[-.92,.48],[-.66,.77],[-.42,.66],[-.18,.86],[.19,.82],[.49,.71],[.83,.56]])
    ring = 0.99 * np.array([(np.cos(t), np.sin(t)) for t in np.linspace(0.1, 2*np.pi + .1, 7, endpoint=False)])
    offsets = np.array([[.38,-.2], [.25,.3], [.18,-.31], [-.35,-.3], [-.45,.26], [.26,.18], [-.38,.25]])
    titles = ("A  Estimated poses", "B  Reference poses", "R1–R3  Random support")
    foot = ("COLMAP-retained images", "Same images as A", "Same count as B")
    anchors = (1.7, 6., 10.3)
    for i, (x, pos, color) in enumerate(zip(anchors, (retained, retained, ring), COLORS)):
        y = 3.16
        ax.add_patch(FancyBboxPatch((x-1.53, 2.04), 3.06, 2.28, boxstyle="round,pad=.03,rounding_size=.13",
                                    linewidth=.8, edgecolor="#c8ced6", facecolor="#f7f8fa"))
        ax.add_patch(Rectangle((x-.54, y-.38), 1.08, .76, linewidth=.9, edgecolor="#9ba8b9", facecolor="#e4e9ed"))
        for j, coordinate in enumerate(pos):
            end = offsets[j] if i == 0 else np.array([0.,0.])
            ax.plot([x + coordinate[0], x + end[0]], [y + coordinate[1], y + end[1]],
                    lw=1.2, color=color, alpha=.37)
        ax.scatter(pos[:, 0] + x, pos[:, 1] + y, s=31, color=color, zorder=3)
        ax.text(x, 4.65, titles[i], ha="center", va="center", fontsize=11, weight="semibold")
        ax.text(x, 1.82, foot[i], ha="center", va="center")
        ax.annotate("", (x, 1.19), (x, 1.60), arrowprops=dict(arrowstyle="->", color="#697481"))
        ax.text(x, 1.02, "Fit renderer", ha="center", va="center", color=color, weight="semibold")
        ax.plot([x,x,6], [.82,.72,.46], color="#8b94a0", lw=.8)
    for x, text in ((3.86, "Replace\nposes"), (8.16, "Replace\nviews")):
        ax.annotate("", (x+.44, 3.35), (x-.44, 3.35), arrowprops=dict(arrowstyle="->", color="#30343b"))
        ax.text(x, 2.98, text, ha="center", va="center", fontsize=8)
    ax.text(6., .33, "Identical reference scoring views", ha="center", va="center", weight="semibold",
            bbox=dict(boxstyle="round,pad=.36", ec="#9ba8b9", fc="#edf1f5"))
    save(fig, "diagnostic_protocol")


def draw_effects():
    with (HERE.parent / "evidence/paired_summary.csv").open() as handle:
        rows = [r for r in csv.DictReader(handle) if r["metric"] == "dreamsim"]
    fig, ax = plt.subplots(figsize=(8.1, 4.15), layout="constrained")
    locations, labels = [], []
    for i, capture in enumerate(("WRIVA t04", "Princeton365 35", "Princeton365 131", "Princeton365 98")):
        for j, renderer in enumerate(("nerfacto", "splatfacto")):
            y = 2*i + .68*i + j
            locations.append(y)
            labels.append(f"{capture} · {renderer.title()}")
            selection = [r for r in rows if (r["capture"], r["renderer"]) == (capture, renderer)]
            for prefix, mask, drift, color, marker in (
                ("Pose", lambda r: r["first"] == "A", -.16, COLORS[1], "D"),
                ("Support", lambda r: r["first"] == "B" and r["second"].startswith("R"), .16, COLORS[2], "o"),
            ):
                values = [float(r["mean"]) for r in selection if mask(r)]
                ax.hlines(y + drift, min(values), max(values), color=color, lw=2.3)
                ax.scatter(sorted({min(values),max(values)}), [y+drift]*len({min(values),max(values)}),
                           color=color, marker=marker, s=21, zorder=3)
        if i < 3:
            ax.axhline(y + .84, color="#e6e9ee", lw=.8)
    ax.set(yticks=locations, yticklabels=labels, xlabel="Mean DreamSim improvement")
    ax.invert_yaxis()
    ax.set_xlim(-.027, .616)
    ax.grid(axis="x", color="#e0e5eb", linewidth=.7)
    ax.axvline(0, color="#77818f", linewidth=1.)
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    ax.spines["bottom"].set_color("#99a2ac")
    ax.legend(handles=[
        Line2D([],[],color=COLORS[1],marker="D",label="Pose replacement (A → B)"),
        Line2D([],[],color=COLORS[2],marker="o",label="Support replacement (B → R1–R3)"),
    ], bbox_to_anchor=(0,1.01), loc="lower left", ncol=2, frameon=False)
    save(fig, "primary_dreamsim")


if __name__ == "__main__":
    draw_protocol()
    draw_effects()
