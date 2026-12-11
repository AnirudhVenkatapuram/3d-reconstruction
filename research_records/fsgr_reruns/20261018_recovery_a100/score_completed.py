"""Recover DreamSim from saved pairs, checking historical metric consistency first."""
import csv
import json
import os
from pathlib import Path
import subprocess

RUN = Path(__file__).resolve().parent
OLD = RUN.parent / "20261017_corrected_cuda128"
ROOT = RUN.parents[2]
manifest = json.loads((RUN / "manifest.json").read_text())
old_manifest = json.loads((OLD / "manifest.json").read_text())
python = manifest["dreamsim_python"]
script = RUN / "source/scripts/run_dreamsim_metrics.py"
env = dict(os.environ, PYTHONNOUSERSITE="1", PYTHONPATH="", OMP_NUM_THREADS="4", MKL_NUM_THREADS="4")
rows = list(csv.DictReader((ROOT / "github/jhapl-nerf/results/paper2_fsgr_train_incl.csv").open()))
old_path = Path(next(r["json"] for r in rows if r["variant"] == "A0_splatfacto"))
reference = json.loads(old_path.read_text())
reference_output = RUN / "historical_baseline_rescored.json"
subprocess.run([python, str(script), "--composite-dir", reference["dreamsim_source"]["composite_dir"],
    "--metrics-json", str(old_path), "--stems-from-json", "--dreamsim-type", "open_clip_vitb32",
    "--output-json", str(reference_output)], env=env, check=True)
rescored = json.loads(reference_output.read_text())
expected = {r["image_stem"]: r["dreamsim"] for r in reference["per_image"]}
differences = [abs(r["dreamsim"] - expected[r["image_stem"]]) for r in rescored["per_image"]]
check = {"mean_difference": abs(reference["aggregate"]["dreamsim"] - rescored["aggregate"]["dreamsim"]),
         "max_per_view_difference": max(differences), "reference": str(old_path),
         "repaired_python": python}
(RUN / "metric_consistency.json").write_text(json.dumps(check, indent=2) + "\n")
if check["mean_difference"] > 1e-4 or check["max_per_view_difference"] > 1e-3:
    raise RuntimeError(f"Repaired DreamSim disagrees with historical reference: {check}")
for variant in ["A0_splatfacto", "A0_fsgr_control", "A1_sal_l1", "A2_densify"]:
    metrics = Path(old_manifest["output_dir"]) / variant / "metrics"
    output = metrics / "recovered_dreamsim.json"
    subprocess.run([python, str(script), "--pair-dir", str(metrics / "pairs"),
        "--metrics-json", str(metrics / "metrics.json"), "--dreamsim-type", "open_clip_vitb32",
        "--output-json", str(output), "--output-csv", str(metrics / "recovered_dreamsim.csv")],
        env=env, check=True)
    data = json.loads(output.read_text())
    assert data["step"] == 29999 and {r["image_stem"] for r in data["per_image"]} == set(expected)
    (RUN / (variant + "_metrics.json")).write_text(json.dumps(data, indent=2) + "\n")
    print(variant, data["aggregate"], flush=True)
