#!/usr/bin/env python3
"""Snapshot corrected FSGR and submit a gated dense-view ablation rerun.

Use --prepare-only to validate and inspect the exact plan without submitting.
Submission is resumable: accepted job IDs are saved after every sbatch call.
"""
from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys


VARIANTS = {
    "A0_splatfacto": {"method": "splatfacto"},
    "A0_fsgr_control": {"method": "fsgr", "weighted": False, "dens": 0., "beta": 0.},
    "A1_sal_l1": {"method": "fsgr", "weighted": True, "dens": 0., "beta": 0.},
    "A2_densify": {"method": "fsgr", "weighted": False, "dens": 2., "beta": 0.},
    "A3_perceptual": {"method": "fsgr", "weighted": False, "dens": 0., "beta": .1},
    "A4_full": {"method": "fsgr", "weighted": True, "dens": 2., "beta": .1},
}


def write_json(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, indent=2) + "\n")
    tmp.replace(path)


def prepare(args):
    root = Path(__file__).resolve().parents[2]
    run = args.run_dir.resolve()
    manifest = run / "manifest.json"
    if manifest.exists():
        return json.loads(manifest.read_text())
    if run.exists() and any(run.iterdir()):
        raise RuntimeError(f"Refusing to reuse nonempty run directory: {run}")
    pack = args.pack.resolve()
    transforms = json.loads((pack / "transforms.json").read_text())
    cache = pack / "fsgr_cache"
    index = json.loads((cache / "index.json").read_text())
    cached = {e["stem"] for e in index["entries"] if (cache / e["npz"]).is_file()}
    required = {Path(f).stem for f in transforms["train_filenames"]}
    if required - cached:
        raise RuntimeError(f"Missing training cache entries: {sorted(required-cached)}")
    if not (pack / "images_4").is_dir():
        raise RuntimeError("Expected existing images_4 for the matched rerun")
    if not (args.checkpoint / "model.safetensors").is_file():
        raise RuntimeError(f"Missing pretrained weights at {args.checkpoint}")
    if not args.dreamsim_python.is_file():
        raise RuntimeError(f"Missing DreamSim interpreter: {args.dreamsim_python}")
    run.mkdir(parents=True, exist_ok=True)
    (run / "logs").mkdir()
    source = run / "source"
    shutil.copytree(root / "fsgr/fsgr", source / "python/fsgr", ignore=shutil.ignore_patterns("__pycache__"))
    shutil.copytree(args.vggt / "vggt", source / "python/vggt", ignore=shutil.ignore_patterns("__pycache__"))
    (source / "scripts").mkdir()
    for name in ("run_fsgr_corrected_job.py", "sbatch_fsgr_corrected.slurm"):
        shutil.copy2(root / "fsgr/scripts" / name, source / "scripts" / name)
    for name in ("run_nerf_metrics.py", "run_dreamsim_metrics.py", "slurm_common.sh"):
        shutil.copy2(root / "wriva_work/scripts" / name, source / "scripts" / name)
    hashes = {str(p.relative_to(source)): hashlib.sha256(p.read_bytes()).hexdigest()
              for p in sorted(source.rglob("*")) if p.is_file()}
    value = {"run_dir": str(run), "pack": str(pack), "cache": str(cache),
        "checkpoint": str(args.checkpoint.resolve()), "dreamsim_python": str(args.dreamsim_python),
        "account": args.account, "partition": "gpu", "constraint": args.constraint,
        "conda_environment": "ns2", "load_miniforge_module": False,
        "gcc_module": "gcc/11.4.0", "cuda_module": "cuda/12.8.0",
        "max_iterations": args.max_iterations, "seed": 42, "downscale": 4,
        "normalize_saliency_weights": True, "gradient_checkpointing": True,
        "variants": VARIANTS, "source_sha256": hashes,
        "transforms_sha256": hashlib.sha256((pack / "transforms.json").read_bytes()).hexdigest(),
        "cache_index_sha256": hashlib.sha256((cache / "index.json").read_bytes()).hexdigest(),
        "output_dir": str(pack / ("fsgr_corrected_" + run.name)),
        "created_utc": datetime.datetime.now(datetime.timezone.utc).isoformat()}
    write_json(manifest, value)
    return value


def main():
    user = os.environ.get("USER", "qzf7nj")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--account", default="ml_at_uva")
    parser.add_argument("--constraint", choices=["a6000", "a100_80gb"], default="a6000")
    parser.add_argument("--pack", type=Path, default=Path(
        f"/scratch/{user}/wriva/wriva_work_exports/t02_v01_s00_input_nested_100_train_incl"))
    parser.add_argument("--vggt", type=Path, default=Path(f"/scratch/{user}/vggt"))
    parser.add_argument("--checkpoint", type=Path, default=Path.home() /
        ".cache/huggingface/hub/models--facebook--VGGT-1B/snapshots/860abec7937da0a4c03c41d3c269c366e82abdf9")
    parser.add_argument("--dreamsim-python", type=Path,
        default=Path(f"/scratch/{user}/conda/envs/dreamsim/bin/python"))
    parser.add_argument("--max-iterations", type=int, default=30000)
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()
    manifest = prepare(args)
    run = Path(manifest["run_dir"])
    print(f"Prepared {run}; account={manifest['account']}; 6 variants; {manifest['max_iterations']} iterations", flush=True)
    if args.prepare_only:
        return 0
    # Verify that queued/resumed jobs still use precisely the prepared sources.
    for name, expected in manifest["source_sha256"].items():
        if hashlib.sha256((run / "source" / name).read_bytes()).hexdigest() != expected:
            raise RuntimeError(f"Source snapshot changed: {name}")
    status_path = run / "submission.json"
    status = json.loads(status_path.read_text()) if status_path.exists() else {"jobs": {}, "attempts": []}

    def submit(stage, variant="", dependency=None):
        key = stage + (":" + variant if variant else "")
        if key in status["jobs"]:
            return status["jobs"][key]
        command = ["sbatch", "--parsable", "--account", manifest["account"],
            "--partition", "gpu", "--job-name", "fsgr_fix_" + (variant or stage),
            "--constraint", manifest.get("constraint", "a6000"),
            "--output", str(run / "logs/%x_%j.out"), "--error", str(run / "logs/%x_%j.err"),
            "--export", f"ALL,FSGR_RUN_DIR={run},FSGR_STAGE={stage},FSGR_VARIANT={variant},FSGR_CUDA_ARCH_LIST={'8.0' if manifest.get('constraint') == 'a100_80gb' else '8.6'}"]
        if stage == "preflight":
            command += ["--time", "01:00:00"]
        if stage == "evaluate":
            command += ["--time", "04:00:00"]
        if dependency:
            command += ["--dependency", "afterok:" + str(dependency), "--kill-on-invalid-dep=yes"]
        command += [str(run / "source/scripts/sbatch_fsgr_corrected.slurm")]
        print("Submitting " + key, flush=True)
        try:
            result = subprocess.run(command, text=True, capture_output=True, timeout=45)
            attempt = {"key": key, "command": command, "returncode": result.returncode,
                       "stdout": result.stdout, "stderr": result.stderr}
        except subprocess.TimeoutExpired as exc:
            attempt = {"key": key, "command": command, "error": "sbatch timed out",
                       "stderr": (exc.stderr or b"").decode(errors="replace") if isinstance(exc.stderr, bytes) else exc.stderr}
            status["attempts"].append(attempt)
            write_json(status_path, status)
            raise RuntimeError("sbatch timed out; check Slurm before retrying to avoid duplicate submissions") from exc
        status["attempts"].append(attempt)
        if result.returncode:
            write_json(status_path, status)
            raise RuntimeError(f"sbatch rejected {key}: {result.stderr.strip()}")
        job_id = result.stdout.strip().split(";")[0]
        if not job_id.isdigit():
            write_json(status_path, status)
            raise RuntimeError(f"Unexpected sbatch output: {result.stdout!r}")
        status["jobs"][key] = job_id
        write_json(status_path, status)
        print(f"{key}: {job_id}", flush=True)
        return job_id

    preflight = submit("preflight")
    for variant in manifest["variants"]:
        training = submit("train", variant, preflight)
        submit("evaluate", variant, training)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (RuntimeError, OSError) as error:
        print(str(error), file=sys.stderr)
        raise SystemExit(1)
