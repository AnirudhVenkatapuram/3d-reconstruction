"""Snapshot and submit a three-arm, canary-gated, validation-only screen."""
from __future__ import annotations

import argparse
import datetime
import hashlib
import json
from pathlib import Path
import shlex
import shutil
import subprocess


def write(path, value):
    path.write_text(json.dumps(value, indent=2) + "\n")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run-dir", type=Path, required=True)
    p.add_argument("--base-completion", type=Path, required=True)
    p.add_argument("--wd-source", type=Path, required=True)
    p.add_argument("--arms", nargs="+", choices=["stock", "residual", "wd_r", "wd_r_residual", "fsgr_disabled", "saliency_05", "saliency_10", "saliency_rank", "feature_contrast", "rgb_edges"],
                   default=["stock", "residual", "wd_r"])
    p.add_argument("--reference-run", type=Path,
                   help="Reuse completed control arms with hashed artifacts; submit only --arms")
    p.add_argument("--allow-pending-reference", action="store_true",
                   help="Pin a queued control spec now; report waits for its training array and hashes its finished outputs")
    p.add_argument("--learning-rate-factor", type=float, default=1.)
    p.add_argument("--steps", type=int, default=300)
    p.add_argument("--feature-cache-dir", type=Path)
    p.add_argument("--prepare-guides", action="store_true")
    p.add_argument("--derive-guides-from", type=Path)
    p.add_argument("--guide-cache-layout", choices=["single", "alternatives"], default="single")
    p.add_argument("--guide-saliency-kind", choices=["activation", "saliency_rank", "feature_contrast", "rgb_edges"], default="activation")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--vggt-source", type=Path, default=Path("/scratch/qzf7nj/vggt/vggt"))
    p.add_argument("--prepare-only", action="store_true")
    args = p.parse_args()
    if len(args.arms) != len(set(args.arms)):
        raise ValueError("Arms must be unique")
    if args.steps <= 0:
        raise ValueError("Steps must be positive")
    if any(a in ("saliency_05", "saliency_10", "saliency_rank", "feature_contrast", "rgb_edges") for a in args.arms) and not args.feature_cache_dir:
        raise ValueError("Saliency arms need an explicit training-only feature cache")
    if args.derive_guides_from and (not args.prepare_guides or not args.feature_cache_dir):
        raise ValueError("Derived guides require --prepare-guides and --feature-cache-dir")
    root = Path(__file__).resolve().parents[2]
    run = args.run_dir.resolve()
    run.mkdir(parents=True, exist_ok=True)
    if not (run / "spec.json").exists():
        source = run / "source"
        if source.exists():
            raise RuntimeError("Inspect partial snapshot before retrying")
        completion = json.loads(args.base_completion.read_text())
        config = Path(completion["config"])
        checkpoint = config.parent / "nerfstudio_models/step-000029999.ckpt"
        if not checkpoint.is_file():
            raise FileNotFoundError(checkpoint)
        # Reading saved Python YAML requires the experiment environment.
        import yaml
        saved = yaml.load(config.read_text(), Loader=yaml.Loader)
        pack = saved.pipeline.datamanager.dataparser.data.resolve()
        reference_arms, reference_hashes, reference_pending = {}, {}, []
        reference_dependency = None
        if args.reference_run:
            reference = args.reference_run.resolve()
            reference_spec = json.loads((reference / "spec.json").read_text())
            if reference_spec["config"] != str(config) or reference_spec["seed"] != args.seed or reference_spec["steps"] != args.steps:
                raise RuntimeError("Reference controls do not share this exact base/protocol")
            if reference_spec.get("learning_rate_factor", 1.) != args.learning_rate_factor:
                raise RuntimeError("Reused controls must have the same learning-rate factor")
            reference_hashes[str(reference / "spec.json")] = hashlib.sha256((reference / "spec.json").read_bytes()).hexdigest()
            if args.allow_pending_reference:
                reference_dependency = json.loads((reference / "submission.json").read_text())["jobs"]["pilot"]
                if reference_spec.get("reference_training_dependency"):
                    reference_dependency += ":" + reference_spec["reference_training_dependency"]
            for arm in reference_spec["arms"]:
                if arm in args.arms:
                    continue
                directory = Path(reference_spec.get("reference_arms", {}).get(arm, reference / arm))
                for name in ("training.json", "base_validation/metrics_dreamsim.json", "final_validation/metrics_dreamsim.json"):
                    path = directory / name
                    if not path.exists():
                        if args.allow_pending_reference:
                            reference_pending.append(str(path))
                            continue
                        raise RuntimeError("Wait for completed reference results: " + str(path))
                    reference_hashes[str(path)] = hashlib.sha256(path.read_bytes()).hexdigest()
                reference_arms[arm] = str(directory)
        wd_commit = subprocess.check_output(["git", "-C", str(args.wd_source), "rev-parse", "HEAD"], text=True).strip()
        if wd_commit != "32e3da1b22b2a42c3f8a1cd6d1909732b47b284f":
            raise RuntimeError("Unexpected WD source revision")
        shutil.copytree(root / "fsgr/fsgr", source / "python/fsgr", ignore=shutil.ignore_patterns("__pycache__"))
        shutil.copytree(args.vggt_source, source / "python/vggt", ignore=shutil.ignore_patterns("__pycache__"))
        shutil.copytree(args.wd_source / "wasserstein_distortion", source / "python/wasserstein_distortion",
                        ignore=shutil.ignore_patterns("__pycache__"))
        wd_file = source / "python/wasserstein_distortion/wasserstein_distortion.py"
        content = wd_file.read_text()
        if content.count("from typing import override") != 1:
            raise RuntimeError("Unexpected upstream compatibility import")
        wd_file.write_text(content.replace("from typing import override", "from typing_extensions import override"))
        (source / "licenses").mkdir()
        shutil.copy2(args.wd_source / "LICENSE", source / "licenses/wasserstein-distortion-LICENSE")
        (source / "scripts").mkdir()
        for name in ("evidence_revision_pilot.py", "collect_evidence_revision.py", "make_evidence_panels.py", "prepare_evidence_guides.py", "derive_evidence_guides.py"):
            shutil.copy2(root / "fsgr/scripts" / name, source / "scripts" / name)
        shutil.copy2(root / "wriva_work/scripts/paper1_v2_dreamsim.py", source / "scripts/paper1_v2_dreamsim.py")
        shutil.copy2(root / "fsgr/docs/evidence_based_revision.md", source / "protocol.md")
        # All shared kernels and package executables are resolved explicitly.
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
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export HF_HUB_OFFLINE=1
export TORCH_EXTENSIONS_DIR=/home/qzf7nj/nerf/local_artifacts/fsgr_reruns/20261017_corrected_cuda128/torch_extensions
"""
        shell += "export PYTHONPATH=" + shlex.quote(str(source / "python")) + "\n"
        command = ["/home/qzf7nj/.conda/envs/ns2/bin/python", "-u", str(source / "scripts/evidence_revision_pilot.py"),
                   "--run-dir", str(run)]
        canary = shell
        guide_command = shlex.join(["/home/qzf7nj/.conda/envs/ns2/bin/python", "-u",
                                   str(source / "scripts/prepare_evidence_guides.py"), str(run)]) + "\n"
        if args.prepare_guides and not args.derive_guides_from:
            canary += guide_command
        if args.derive_guides_from:
            (source / "scripts/guides.sh").write_text(shell + guide_command)
        canary += "\n".join(shlex.join(command + ["--arm", arm, "--steps", "3", "--canary"])
                                         for arm in args.arms) + "\n"
        (source / "scripts/canary.sh").write_text(canary)
        pilot = shell + 'arms=(' + ' '.join(args.arms) + ')\narm="${arms[${SLURM_ARRAY_TASK_ID}]}"\n'
        pilot += shlex.join(command) + ' --arm "${arm}" --steps ' + str(args.steps) + '\n'
        ds = "/scratch/qzf7nj/conda/envs/fsgr_dreamsim_recovery/bin/python"
        for label in ("base_validation", "final_validation"):
            pilot += shlex.join([ds, str(source / "scripts/paper1_v2_dreamsim.py"), "--evaluation"]) + " " + shlex.quote(str(run)) + '/"${arm}"/' + label + "\n"
        (source / "scripts/pilot.sh").write_text(pilot)
        spec = dict(created_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(), account="ml_at_uva",
                    run_dir=str(run), config=str(config), checkpoint=str(checkpoint), pack=str(pack),
                    seed=args.seed, steps=args.steps, arms=list(reference_arms) + args.arms,
                    submitted_arms=args.arms, reference_arms=reference_arms,
                    learning_rate_factor=args.learning_rate_factor,
                    reference_artifact_sha256=reference_hashes, topology="fixed",
                    reference_pending_artifacts=reference_pending,
                    reference_training_dependency=reference_dependency,
                    selection_split="explicit validation", reporting_test_scored=False,
                    feature_cache_dir=str(args.feature_cache_dir.resolve()) if args.feature_cache_dir else None,
                    prepare_guides=args.prepare_guides,
                    guide_saliency_kind=args.guide_saliency_kind,
                    derive_guides_from=str(args.derive_guides_from.resolve()) if args.derive_guides_from else None,
                    feature_cache_dirs={arm:str(args.feature_cache_dir.resolve() / arm) for arm in args.arms}
                                       if args.derive_guides_from or args.guide_cache_layout == "alternatives" else {},
                    vggt_checkpoint="/home/qzf7nj/.cache/huggingface/hub/models--facebook--VGGT-1B/snapshots/860abec7937da0a4c03c41d3c269c366e82abdf9",
                    wd_source_commit=wd_commit,
                    wd_compatibility_change="typing.override -> typing_extensions.override only",
                    base_config_sha256=hashlib.sha256(config.read_bytes()).hexdigest(),
                    checkpoint_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
                    source_sha256={str(x.relative_to(source)):hashlib.sha256(x.read_bytes()).hexdigest()
                                   for x in source.rglob("*") if x.is_file()})
        write(run / "spec.json", spec)
    spec = json.loads((run / "spec.json").read_text())
    for name, digest in spec["source_sha256"].items():
        if hashlib.sha256((run / "source" / name).read_bytes()).hexdigest() != digest:
            raise RuntimeError("Snapshot changed: " + name)
    print("Prepared", run, flush=True)
    if args.prepare_only:
        return
    (run / "logs").mkdir(exist_ok=True)
    status_file = run / "submission.json"
    status = json.loads(status_file.read_text()) if status_file.exists() else dict(jobs={}, attempts=[])

    def submit(key, extra):
        if key in status["jobs"]:
            return status["jobs"][key]
        if key == "report":
            resources = ["--partition=standard", "--cpus-per-task=1", "--mem=2G"]
        elif key == "guides":
            resources = ["--partition=standard", "--cpus-per-task=4", "--mem=16G"]
        else:
            resources = ["--partition=gpu", "--gres=gpu:1", "--constraint=a6000|a40", "--cpus-per-task=4", "--mem=32G"]
        cmd = ["sbatch", "--parsable", "--account=ml_at_uva"] + resources + [
               f"--output={run}/logs/%x_%A_%a.out", f"--error={run}/logs/%x_%A_%a.err"] + extra
        response = subprocess.run(cmd, capture_output=True, text=True, timeout=45)
        status["attempts"].append(dict(key=key, command=cmd, stdout=response.stdout,
                                       stderr=response.stderr, returncode=response.returncode))
        write(status_file, status)
        if response.returncode:
            raise RuntimeError(response.stderr)
        job = response.stdout.strip().split(";")[0]
        if not job.isdigit():
            raise RuntimeError("Unexpected job ID: " + response.stdout)
        status["jobs"][key] = job
        write(status_file, status)
        print(key, job, flush=True)
        return job

    canary_dependency = []
    if spec.get("derive_guides_from"):
        guides = submit("guides", ["--time=00:30:00", "--job-name=fsgr_derive_guides", str(run / "source/scripts/guides.sh")])
        canary_dependency = ["--dependency=afterok:" + guides, "--kill-on-invalid-dep=yes"]
    canary = submit("canary", ["--time=00:15:00", "--job-name=fsgr_evidence_canary"] + canary_dependency + [str(run / "source/scripts/canary.sh")])
    count = len(spec.get("submitted_arms", spec["arms"]))
    pilot = submit("pilot", ["--time=01:00:00", "--job-name=fsgr_evidence_pilot", f"--array=0-{count-1}%1",
                            "--dependency=afterok:" + canary, "--kill-on-invalid-dep=yes", str(run / "source/scripts/pilot.sh")])
    # The collector is CPU-only and runs even if an arm fails.
    submit("report", ["--time=00:05:00", "--job-name=fsgr_evidence_report",
                      "--dependency=afterany:" + pilot + (":" + spec["reference_training_dependency"] if spec.get("reference_training_dependency") else ""),
                      "--wrap=" + shlex.join(["/home/qzf7nj/.conda/envs/ns2/bin/python",
                                              str(run / "source/scripts/collect_evidence_revision.py"), str(run)])])


if __name__ == "__main__":
    main()
