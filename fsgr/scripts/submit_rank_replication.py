"""Train fresh WRIVA seed-43 bases, then submit the locked rank-guide comparison.

The baseline runner and continuation code are snapshotted before submission.
No reporting-test evaluation is invoked in either stage.
"""
import argparse
import hashlib
import json
from pathlib import Path
import shlex
import shutil
import subprocess
import sys


PYTHON = "/home/qzf7nj/.conda/envs/ns2/bin/python"


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def launch_continuation(run):
    spec = json.loads((run / "spec.json").read_text())
    source = run / "source"
    for name, digest in spec["source_sha256"].items():
        if sha(source / name) != digest:
            raise RuntimeError("Replication source changed: " + name)
    base = Path(spec["base_output"])
    initialization = json.loads((base / "initialization.json").read_text())
    old = json.loads(Path(spec["seed42_initialization"]).read_text())
    if initialization["seed"] != 43 or initialization["parameters_sha256"]["means"] == old["parameters_sha256"]["means"]:
        raise RuntimeError("Replication must use a newly trained Gaussian initialization")
    import yaml
    completion = json.loads((base / "training_complete.json").read_text())
    fresh = yaml.load(Path(completion["config"]).read_text(), Loader=yaml.Loader)
    original = yaml.load(Path(spec["reference_config"]).read_text(), Loader=yaml.Loader)
    checks = dict(model_recipe_unchanged=vars(fresh.pipeline.model) == vars(original.pipeline.model),
        optimizer_recipe_unchanged=fresh.optimizers == original.optimizers,
        canonical_pack_unchanged=fresh.pipeline.datamanager.dataparser.data == original.pipeline.datamanager.dataparser.data,
        seed_is_43=fresh.machine.seed == 43, fresh_initialization=True, reporting_test_scored=False)
    if not all(checks[k] for k in checks if k != "reporting_test_scored"):
        raise RuntimeError("Fresh baseline recipe differs: " + str(checks))
    (run / "FRESH_BASE_AUDIT.json").write_text(json.dumps(checks, indent=2) + "\n")
    destination = base.parent / "continuation"
    review = run / "continuation"
    if review.exists() and review.resolve() != destination.resolve():
        raise RuntimeError("Preserve existing continuation; choose a fresh recovery directory")
    command = [PYTHON, str(source / "repo/fsgr/scripts/submit_evidence_revision.py"),
        "--run-dir", str(destination), "--base-completion", str(base / "training_complete.json"),
        "--wd-source", spec["wd_source"], "--vggt-source", str(source / "python/vggt"),
        "--arms", "stock", "fsgr_disabled", "saliency_rank", "--steps", "3000",
        "--learning-rate-factor", ".1", "--seed", "43",
        "--feature-cache-dir", spec["guide_cache_root"], "--guide-cache-layout", "alternatives"]
    subprocess.run(command, check=True)
    if not review.exists():
        review.symlink_to(destination, target_is_directory=True)


def submit(root, protocol):
    repo = Path(__file__).resolve().parents[2]
    run = root / f"20261027_wriva_rank_t02_seed43_{protocol}_v1"
    if run.exists():
        raise RuntimeError("Refusing to overwrite a replication: " + str(run))
    source = run / "source"
    mini = source / "repo"
    reference_dir = root / f"20261027_wriva_guide_placement_{protocol}_v2"
    reference = json.loads((reference_dir / "spec.json").read_text())
    config = Path(reference["config"])
    cell = config.parents[4]
    if not (cell / "initialization.json").is_file():
        raise FileNotFoundError(cell / "initialization.json")
    shutil.copytree(repo / "fsgr/fsgr", mini / "fsgr/fsgr", ignore=shutil.ignore_patterns("__pycache__"))
    (mini / "fsgr/scripts").mkdir()
    for name in ("submit_evidence_revision.py", "evidence_revision_pilot.py", "collect_evidence_revision.py",
                 "make_evidence_panels.py", "prepare_evidence_guides.py", "derive_evidence_guides.py", "submit_rank_replication.py"):
        shutil.copy2(repo / "fsgr/scripts" / name, mini / "fsgr/scripts" / name)
    (mini / "fsgr/docs").mkdir()
    shutil.copy2(repo / "fsgr/docs/evidence_based_revision.md", mini / "fsgr/docs/evidence_based_revision.md")
    (mini / "wriva_work/scripts").mkdir(parents=True)
    for name in ("paper1_v2_run.py", "paper1_v2_dreamsim.py"):
        shutil.copy2(repo / "wriva_work/scripts" / name, mini / "wriva_work/scripts" / name)
    shutil.copytree(reference_dir / "source/python/vggt", source / "python/vggt", ignore=shutil.ignore_patterns("__pycache__"))
    base_output = Path("/scratch/qzf7nj/wriva/fsgr_research") / run.name / "base"
    shell = """#!/bin/bash
set -euo pipefail
module load gcc/11.4.0
module load cuda/12.8.0
export PATH=/home/qzf7nj/.conda/envs/ns2/bin:"${PATH}"
export PYTHONNOUSERSITE=1
export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4
export TORCH_CUDA_ARCH_LIST=8.6
export MAX_JOBS=4
export HF_HUB_OFFLINE=1
export TORCH_EXTENSIONS_DIR=/home/qzf7nj/nerf/local_artifacts/fsgr_reruns/20261017_corrected_cuda128/torch_extensions
"""
    shell += "export PYTHONPATH=" + shlex.quote(str(mini / "fsgr")) + "\n"
    baseline_command = [PYTHON, "-u", str(mini / "wriva_work/scripts/paper1_v2_run.py"),
        "--pack", reference["pack"], "--output", str(base_output), "--renderer", "splatfacto",
        "--track", protocol, "--pose-source", "wriva", "--seed", "43", "--iterations", "30000",
        "--execute", "--skip-eval"]
    (source / "baseline.sh").write_text(shell + shlex.join(baseline_command) + "\n")
    driver = [PYTHON, str(mini / "fsgr/scripts/submit_rank_replication.py"), "--launch-continuation", str(run)]
    (source / "continue.sh").write_text(shell + shlex.join(driver) + "\n")
    spec = dict(account="ml_at_uva", capture="t02", protocol=protocol, training_seed=43, continuation_seed=43,
        fixed_candidate="saliency_rank, lambda1, beta0, densitylambda0,3000updates,0.1LR",
        selection_capture="t02 seed42 validation only; no further tuning in confirmation",
        reference_config=str(config), base_output=str(base_output), seed42_initialization=str(cell / "initialization.json"),
        guide_cache_root=reference["feature_cache_dir"],
        wd_source=str(root / "literature_sources/wasserstein-distortion"),
        source_sha256={str(p.relative_to(source)):sha(p) for p in source.rglob("*") if p.is_file()})
    (run / "spec.json").write_text(json.dumps(spec, indent=2) + "\n")
    (run / "logs").mkdir()
    def sbatch(name, resources, script, dependency=None):
        cmd = ["sbatch", "--parsable", "--account=ml_at_uva", "--job-name=" + name,
               "--output=" + str(run / "logs/%x_%j.out"), "--error=" + str(run / "logs/%x_%j.err")] + resources
        if dependency:
            cmd += ["--dependency=afterok:" + dependency, "--kill-on-invalid-dep=yes"]
        cmd += [str(script)]
        result = subprocess.run(cmd, capture_output=True, text=True, check=True)
        job = result.stdout.strip().split(";")[0]
        if not job.isdigit():
            raise RuntimeError("Unexpected job response: " + result.stdout)
        return dict(job_id=job, command=cmd)
    native = sbatch("fsgr_fresh_s43", ["--partition=gpu", "--constraint=a6000|a40", "--gres=gpu:1",
        "--cpus-per-task=4", "--mem=32G", "--time=00:20:00"], source / "baseline.sh")
    launcher = sbatch("fsgr_s43_launch", ["--partition=standard", "--cpus-per-task=1", "--mem=8G",
        "--time=00:10:00"], source / "continue.sh", native["job_id"])
    (run / "submission.json").write_text(json.dumps(dict(baseline=native, launcher=launcher), indent=2) + "\n")
    print(protocol, json.dumps(dict(baseline=native["job_id"], launcher=launcher["job_id"])), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", type=Path)
    parser.add_argument("--launch-continuation", type=Path)
    args = parser.parse_args()
    if args.launch_continuation:
        launch_continuation(args.launch_continuation)
    elif args.run_root:
        for protocol in ("reconstruction", "heldout"):
            submit(args.run_root.resolve(), protocol)
    else:
        parser.error("Choose --run-root or --launch-continuation")
