"""Collect the completed corrected-run metrics without substituting old results."""
import csv
import datetime
import json
import subprocess
from pathlib import Path

RUN = Path(__file__).resolve().parent
ROOT = RUN.parents[2]
manifest = json.loads((RUN / "manifest.json").read_text())
submitted = json.loads((RUN / "submission.json").read_text())["jobs"]
old_rows = list(csv.DictReader((ROOT / "github/jhapl-nerf/results/paper2_fsgr_train_incl.csv").open()))
original = {r["variant"]: r for r in old_rows}
old_baseline = json.loads(Path(original["A0_splatfacto"]["json"]).read_text())
old_views = {r["image_stem"]: r for r in old_baseline["per_image"]}
loaded = {}
for variant in manifest["variants"]:
    path = RUN / (variant + "_metrics.json")
    if not path.exists():
        continue
    data = json.loads(path.read_text())
    assert data["step"] == manifest["max_iterations"] - 1
    assert data["aggregate"]["dreamsim_type"] == "open_clip_vitb32"
    assert {r["image_stem"] for r in data["per_image"]} == set(old_views)
    loaded[variant] = data
new_baseline = {r["image_stem"]: r for r in loaded.get("A0_splatfacto", {}).get("per_image", [])}
summary, per_view = [], []
for variant in manifest["variants"]:
    data = loaded.get(variant)
    row = {"variant": variant, "status": "complete" if data else "no completed metrics",
           "psnr": None, "ssim": None, "lpips": None, "dreamsim": None,
           "delta_dreamsim_vs_original_variant": None, "delta_dreamsim_vs_original_baseline": None}
    if data:
        row.update({k: data["aggregate"][k] for k in ["psnr", "ssim", "lpips", "dreamsim"]})
        row["delta_dreamsim_vs_original_baseline"] = row["dreamsim"] - float(original["A0_splatfacto"]["dreamsim"])
        if variant in original:
            row["delta_dreamsim_vs_original_variant"] = row["dreamsim"] - float(original[variant]["dreamsim"])
        for view in data["per_image"]:
            stem = view["image_stem"]
            per_view.append({"variant": variant, "stem": stem, "psnr": view["psnr"],
                "dreamsim": view["dreamsim"],
                "delta_vs_original_baseline": view["dreamsim"] - old_views[stem]["dreamsim"],
                "delta_vs_corrected_baseline": view["dreamsim"] - new_baseline[stem]["dreamsim"] if new_baseline else None})
    summary.append(row)
for name, rows in [("comparison.csv", summary), ("per_view_comparison.csv", per_view)]:
    if rows:
        with (RUN / name).open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
states = subprocess.run(["sacct", "-j", ",".join(submitted.values()), "--format=JobID,State,ExitCode", "-P"],
                        text=True, capture_output=True, check=True).stdout
def fmt(value):
    return "—" if value is None else f"{value:.4f}"
lines = ["# Corrected FSGR results", "", datetime.datetime.now(datetime.timezone.utc).isoformat(), "",
    f"Completed metric sets: **{len(loaded)}/6**. Same intended shared train/test views, seed 42, 30,000 steps.",
    "DreamSim ↓ uses open_clip_vitb32. Missing results are not replaced by historical scores.", "",
    "| Variant | Status | PSNR ↑ | SSIM ↑ | LPIPS ↓ | DreamSim ↓ | Δ DS vs original same variant |",
    "|---|---|---:|---:|---:|---:|---:|"]
for row in summary:
    lines.append("| " + " | ".join([row["variant"], row["status"]] +
        [fmt(row[k]) for k in ["psnr", "ssim", "lpips", "dreamsim", "delta_dreamsim_vs_original_variant"]]) + " |")
lines += ["", "Original Splatfacto DreamSim: 0.1021. Original full FSGR: 0.2008.",
          "Negative deltas indicate improvement. Single-seed comparisons do not establish statistical significance.",
          "", "Slurm accounting:", "", "```text", states.rstrip(), "```", ""]
(RUN / "RESULTS.md").write_text("\n".join(lines))
print("\n".join(lines))
