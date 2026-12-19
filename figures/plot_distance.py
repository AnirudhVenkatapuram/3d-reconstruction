"""Validate the exploratory distance results and plot mean DreamSim by target group."""
import csv
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
with (HERE.parent / "evidence/distance_stratification.csv").open() as handle:
    rows = list(csv.DictReader(handle))
results = {(r["scene"], r["renderer"], r["metric"], r["retained_distance_tertile"]): float(r["mean"]) for r in rows}
scenes = ("35", "131", "98")
renderers = ("nerfacto", "splatfacto")
metrics = ("dreamsim", "psnr", "ssim", "lpips")
keys = [(s, r,m) for s in scenes for r in renderers for m in metrics]
assert len(results) == len(keys) * 3
assert all(results[k+("far",)] > max(results[k+("near",)],results[k+("middle",)]) for k in keys)
print(f"The farthest group has the largest mean gain in all {len(keys)} comparisons.")

fig, ax = plt.subplots(figsize=(7.9, 2.4), layout="constrained")
positions = [(s,r) for s in scenes for r in renderers]
for group,label,marker,color,delta in [
    ("near","Nearest third","s","#676b78",-.19),("middle","Middle third","^","#d28943",0),
    ("far","Farthest third","o","#16806e",.19),
]:
    ax.scatter([results[s,r,"dreamsim",group] for s,r in positions],
               [i+delta for i in range(len(positions))], s=25, marker=marker,color=color,label=label,zorder=3)
ax.set(yticks=list(range(len(positions))), yticklabels=[f"{s} · {r.title()}" for s,r in positions],
       xlabel="Mean DreamSim improvement over retained support", xlim=(-.03,.22))
ax.invert_yaxis()
ax.axvline(0, color="#9298a3", lw=1)
ax.grid(axis="x",color="#e2e4e9",lw=.7)
ax.spines[["top","right","left"]].set_visible(False)
ax.tick_params(axis="y",length=0)
ax.legend(ncol=3, frameon=False, loc="lower left", bbox_to_anchor=(0,1.0), fontsize=8)
fig.savefig(HERE / "distance_effects.pdf")
fig.savefig(HERE / "distance_effects.png", dpi=195)
