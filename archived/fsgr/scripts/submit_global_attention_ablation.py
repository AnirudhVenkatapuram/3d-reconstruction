"""Freeze and run genuine-attention ablations on all100 t02 recreation images.

All ten601-step correctness canaries must pass before the30 fixed30k runs.
Canaries never use image quality to choose an arm. The afterany collector keeps
missing runs and failures; only the five designated validation views are scored.
"""
from pathlib import Path
import argparse
import copy
import datetime
import json
import shlex
import shutil
import subprocess
import sys

from run_global_attention_ablation import ARMS, derive_source, read, sha, validate_cache, write

PYTHON = "/home/qzf7nj/.conda/envs/ns2/bin/python"
METRIC_PYTHON = "/scratch/qzf7nj/conda/envs/fsgr_dreamsim_recovery/bin/python"
BASE = Path("/scratch/qzf7nj/wriva/fsgr_research/20261028_wriva_original_components_v2")
MANIFEST = Path("/scratch/qzf7nj/wriva/paper1_v2/hardware/20261028_a6000_harmonization_v1/effective_manifest.json")
CEILING = 5_000_000


def validate_manifest(path):
    import numpy as np
    manifest = read(path)
    if manifest.get("version") != 1 or set(manifest.get("maps", {})) != {"magnitude", "attention", "shuffled_attention"}:
        raise RuntimeError("Expected version1 manifest with three matched guide caches")
    pack = Path(manifest["pack"])
    data = read(pack / "transforms.json")
    stems = {Path(name).stem for name in data["train_filenames"]}
    protocol = manifest.get("protocol", "reconstruction")
    capture = manifest.get("capture", "t02")
    if capture not in {"t02", "t04"}:raise RuntimeError("Unknown canonical capture")
    if protocol not in {"reconstruction", "heldout"}:raise RuntimeError("Unknown exposure protocol")
    required = (100 if protocol == "reconstruction" else 85) if capture == "t02" else (300 if protocol == "reconstruction" else 255)
    if len(stems) != required or set(manifest["training_stems"]) != stems or len(manifest["training_stems"]) != required:
        raise RuntimeError(f"Manifest must declare exactly{required} t02 training stems")
    if manifest["transforms_sha256"] != sha(pack / "transforms.json"):
        raise RuntimeError("Manifest pack identity differs")
    contexts = manifest["context_membership"]
    if set(contexts) != stems:
        raise RuntimeError("Manifest must declare all100 four-view contexts")
    definition = manifest["extraction_definition"]
    if definition.get("context_size") != 4 or definition.get("query") != "camera_only" or definition.get("layer") != -1:
        raise RuntimeError("Global attention must use declared last-block four-view camera queries")
    audits = {}
    for kind, item in manifest["maps"].items():
        cache = Path(item["path"])
        if sha(cache / "provenance.json") != item["provenance_sha256"]:
            raise RuntimeError("Pinned cache provenance changed: " + kind)
        audit = validate_cache(pack, cache)
        if audit["protocol"] != protocol:
            raise RuntimeError("Manifest/cache exposure protocol differs")
        if audit["capture"] != capture:
            raise RuntimeError("Manifest/cache capture differs")
        if audit["context_membership"] != contexts:
            raise RuntimeError("Matched caches must use identical ordered image contexts")
        audits[kind] = audit
    # Placement control must preserve each source map's exact stored histogram.
    caches = {kind: Path(item["path"]) for kind, item in manifest["maps"].items()}
    attention = {e["stem"]: e["npz"] for e in read(caches["attention"] / "index.json")["entries"]}
    shuffled = {e["stem"]: e["npz"] for e in read(caches["shuffled_attention"] / "index.json")["entries"]}
    for stem in sorted(stems):
        with np.load(caches["attention"] / attention[stem]) as x:
            original = np.asarray(x["saliency"]).flatten()
        with np.load(caches["shuffled_attention"] / shuffled[stem]) as x:
            control = np.asarray(x["saliency"]).flatten()
        if not np.array_equal(np.sort(original), np.sort(control)):
            raise RuntimeError("Shuffled placement control changed the map histogram: " + stem)
    return manifest, audits


def prepare(repo, stage, cache_manifest, canary_concurrency=3, full_concurrency=6, arm_names=None):
    if stage.exists():
        raise RuntimeError("Preserve existing attention stage")
    priority_source = repo / "fsgr/fsgr/research/attention_priority.py"
    if not priority_source.is_file():
        raise RuntimeError("The detached attention/error priority module must exist before source freeze")
    manifest, audits = validate_manifest(cache_manifest)
    protocol = manifest.get("protocol", "reconstruction")
    capture = manifest.get("capture", "t02")
    observed = protocol == "reconstruction"
    selected_arms = ARMS if arm_names is None else {name: ARMS[name] for name in arm_names}
    if not {"native", "disabled", "error_adc", "attention_error_adc", "shifted_attention_error_adc"} <= set(selected_arms):
        raise RuntimeError("The main attention/error contrast and all its controls are required")
    if arm_names is not None and len(arm_names) != len(set(arm_names)):
        raise RuntimeError("Duplicate attention arms")
    canonical = read(BASE / "cases" / protocol / "spec.json")
    for name, digest in canonical["source_sha256"].items():
        if sha(BASE / "source" / name) != digest:
            raise RuntimeError("Original frozen training source changed: " + name)
    stage.mkdir(parents=True)
    stage = stage.resolve()
    source = stage / "source"
    shutil.copytree(BASE / "source", source, ignore=shutil.ignore_patterns("__pycache__"))
    scripts = source / "scripts"
    derived, replacements = derive_source((scripts / "run_canonical_components.py").read_text())
    (scripts / "run_attention_components_derived.py").write_text(derived)
    for name in ["run_global_attention_ablation.py", "submit_global_attention_ablation.py"]:
        shutil.copy2(repo / "fsgr/scripts" / name, scripts / name)
    shutil.copy2(priority_source, source / "python/fsgr/research/attention_priority.py")
    write(source / "ATTENTION_DERIVATION.json", dict(parent=str(BASE / "source"),
        parent_runner_sha256=sha(scripts / "run_canonical_components.py"), replacements=replacements,
        cache_validation="Training-only four-view contexts instead of old single-image cache; beta0 saliency-only IO",
        model_source_modified=False, new_schedule=False, all_report_targets_in_training=observed,
        dynamic_priority="Detached actual render/GT residual sets the ADC priority after native RGB loss; no added error loss"))
    (stage / "inputs").mkdir()
    shutil.copy2(cache_manifest, stage / "inputs/cache_manifest.json")
    shutil.copy2(MANIFEST, stage / "inputs/reference_manifest.json")
    frozen = {str(p.relative_to(source)): sha(p) for p in source.rglob("*") if p.is_file()}
    references = read(MANIFEST)
    pack = str(Path(manifest["pack"]).resolve())
    caches = {arm: str(Path(manifest["maps"][knobs["map_kind"]]["path"]).resolve()) for arm, knobs in selected_arms.items()}
    cases = {}
    for seed in [42, 43, 44]:
        cell = next(c for c in references["cells"] if c["cell_id"] == f"{capture}_100_{protocol}_wriva_splatfacto_seed{seed}")
        original_reference = Path(cell["output"]) / "initialization.json"
        reference = stage / "inputs" / f"seed{seed}_initialization.json"
        shutil.copy2(original_reference, reference)
        init = read(reference)
        if init["seed"] != seed or init["count"] != 50000:
            raise RuntimeError("Incorrect declared seed initialization")
        env = read(Path(cell["output"]) / "environment.json")
        pins = {row["path"]: row["sha256"] for row in env["sources"].values()}
        pins.update({str(reference): sha(reference), str(Path(pack) / "transforms.json"): sha(Path(pack) / "transforms.json"),
                     str(stage / "inputs/cache_manifest.json"): sha(stage / "inputs/cache_manifest.json")})
        for cache in set(caches.values()):
            pins[str(Path(cache) / "provenance.json")] = sha(Path(cache) / "provenance.json")
        case = stage / "cases" / f"seed{seed}"
        case.mkdir(parents=True)
        (case / "source").symlink_to(source, target_is_directory=True)
        spec = dict(tag=stage.name, capture=capture, protocol=protocol, training_seed=seed,
            pack=pack, feature_cache_dirs=caches, feature_cache_dir=caches["attention_error_adc"],
            vggt_checkpoint=canonical["vggt_checkpoint"], reference_initialization=str(reference),
            reference_cell=cell["cell_id"], arms=selected_arms, canary_steps=601, full_steps=30000,
            source_sha256=frozen, input_sha256=pins, cache_manifest=str(stage / "inputs/cache_manifest.json"),
            cache_audit=audits, resource_stop_gaussians=CEILING, algorithmic_point_cap=False,
            resource_rule="Abort before final population after duplicate/two-child split would exceed5M; no pruning/capping/resume; temporary split buffer not bounded",
            evaluation_images_intentionally_in_training=observed, independent_validation=not observed,
            validation_only=True, reporting_test_scored=False, teacher_live_during_training=False,
            teacher_context_size=4, source_schedule="Native warmup/refinement unchanged; no guidance-specific schedule",
            selection_scope="Validation-designated recreation scores only; no automatic candidate promotion or reporting evaluation")
        write(case / "spec.json", spec)
        cases[str(seed)] = str(case)
    tasks = [dict(seed=seed, arm=arm, case=cases[str(seed)]) for seed in [42, 43, 44] for arm in selected_arms]
    canaries = [dict(seed=42, arm=arm, case=cases["42"]) for arm in selected_arms]
    plan = dict(tag=stage.name, stage=str(stage), account="ml_at_uva", gpu="NVIDIA RTX A6000", constraint="a6000",
        capture=capture, protocol=protocol, cases=cases, arms=selected_arms, tasks=tasks, canary_tasks=canaries, canary_steps=601, full_steps=30000,
        source_sha256=frozen, case_spec_sha256={seed: sha(Path(case) / "spec.json") for seed, case in cases.items()},
        cache_manifest_sha256=sha(stage / "inputs/cache_manifest.json"),
        reference_manifest_sha256=sha(stage / "inputs/reference_manifest.json"),
        canary_concurrency=canary_concurrency, full_concurrency=full_concurrency,
        training_count=len(manifest["training_stems"]), validation_count=5 if capture == "t02" else 15,
        reporting_count=10 if capture == "t02" else 30, initial_count=50000,
        evaluation_images_intentionally_in_training=observed, independent_validation=not observed,
        teacher_contexts_only_training_images=True,
        reporting_test_scored=False, quality_stopping=False, automatic_method_promotion=False,
        resource_stop_gaussians=CEILING, significance_scope="Three seeds are exploratory replication, not proof of significance; paired per-view/seed outcomes retained",
        primary_contrast="attention_error_adc versus error_adc: add genuine attention to the same current-error steering mechanism",
        secondary_contrasts=["attention_error_adc versus native and disabled", "attention_error_adc versus shifted_attention_error_adc", "attention_adc versus magnitude_adc and shifted_attention_adc", "attention_adc_l1 versus attention_adc and attention_l1"],
        inference_unit="Independent training seeds within one fixed capture; correlated image views are not independent scene replicates",
        confirmation_rule="No statistical-significance claim from the three-seed screen. If a configuration merits confirmation, lock it before additional initial-seed/site runs; retain all failures and do not rerun until a desirable score appears.",
        gate="All10seed42 canaries pass initialization/camera/RGB/finite/refinement/priority checks; no quality selection before30fixed30k runs",
        phase="phase1_map_isolation_not_full_figure",
        negative_control="Deterministic cyclic image-space shift preserves exact stored histogram and local pattern while misaligning the map; manifest key shuffled_attention retained for compatibility",
        first_isolation="beta0; native vsdisabled; matched magnitude vs genuine attention vs exact-histogram cyclically shifted attention; ADC/L1/both .25; error-only vsattention×error vsshifted-attention×error ADC .25")
    write(stage / "PLAN.json", plan)
    shell = """#!/bin/bash
set -euo pipefail
module load gcc/11.4.0
module load cuda/12.8.0
export PATH=/home/qzf7nj/.conda/envs/ns2/bin:"${PATH}"
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 MAX_JOBS=4 HF_HUB_OFFLINE=1
export TORCH_CUDA_ARCH_LIST='8.0;8.6'
export TORCH_EXTENSIONS_DIR=/scratch/qzf7nj/wriva/paper1_v2/torch_extensions_cuda128
"""
    shell += "export PYTHONPATH=" + shlex.quote(str(source / "python")) + "\n"
    command = [PYTHON, str(scripts / "submit_global_attention_ablation.py"), "--plan", str(stage / "PLAN.json"), "--phase"]
    for phase in ["canary", "full"]:
        (stage / f"{phase}.sh").write_text(shell + shlex.join(command + [phase, "--task"]) + ' "$SLURM_ARRAY_TASK_ID"\n')
    cpu = "#!/bin/bash\nset -euo pipefail\nexport PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1\n"
    (stage / "release.sh").write_text(cpu + shlex.join(command + ["verify", "--release-full"]) + "\n")
    (stage / "collect.sh").write_text(cpu + shlex.join(command + ["collect"]) + "\n")
    write(stage / "execution.json", dict(status="prepared_no_jobs", jobs={}, plan_sha256=sha(stage / "PLAN.json"),
        batch_sha256={p.name: sha(p) for p in stage.glob("*.sh")}))
    alias = repo.parents[1] / "local_artifacts/fsgr_research" / stage.name
    if alias.exists() or alias.is_symlink():
        raise RuntimeError("Preserve existing attention alias")
    alias.symlink_to(stage, target_is_directory=True)
    checked(stage / "PLAN.json")
    return stage / "PLAN.json"


def checked(path):
    plan = read(path)
    stage = Path(plan["stage"])
    receipt = read(stage / "execution.json")
    if sha(path) != receipt["plan_sha256"]:
        raise RuntimeError("Attention plan changed")
    for name, digest in plan["source_sha256"].items():
        if sha(stage / "source" / name) != digest:
            raise RuntimeError("Frozen attention source changed: " + name)
    for seed, case in plan["cases"].items():
        if sha(Path(case) / "spec.json") != plan["case_spec_sha256"][seed]:
            raise RuntimeError("Attention case changed")
    for name, digest in receipt["batch_sha256"].items():
        if sha(stage / name) != digest:
            raise RuntimeError("Attention batch script changed")
    if sha(stage / "inputs/cache_manifest.json") != plan["cache_manifest_sha256"]:
        raise RuntimeError("Cache manifest changed")
    return plan, receipt


def canary_gate(plan):
    rows, first = [], None
    expected_steps = plan.get("canary_steps", 601)
    for task in plan["canary_tasks"]:
        output = Path(task["case"]) / ("canary_" + task["arm"])
        audit = read(output / "component_audit.json")
        state = read(output / "initial_state_audit.json")
        if (audit["status"] != "passed" or audit["iterations"] != expected_steps or audit["gpu"] != plan["gpu"] or
                audit["settings"] != plan["arms"][task["arm"]] or audit["reporting_test_scored"]):
            raise RuntimeError("Canary did not execute the frozen design")
        if first is not None and state != first:
            raise RuntimeError("Initial optimizer/sampler/RNG/native state differs across attention arms")
        first = state
        stats = audit["statistics"]
        if not any(event["step"] == 600 for event in stats["refinement_events"]):
            raise RuntimeError("Canary did not exercise actual native refinement")
        if stats["rgb_path_audit"]["max_absolute"] != 0 or stats["feature_active_steps"] != 0:
            raise RuntimeError("Canary changed the RGB path or enabled feature loss")
        priority = stats["priority_audit"]
        dynamic = bool(plan["arms"][task["arm"]].get("priority_mode"))
        if priority["active_steps"] != (expected_steps if dynamic else 0):
            raise RuntimeError("Canary did not exercise priority on every declared update")
        if dynamic and (not priority["map_sizes"] or not any(row["step"] == 600 for row in priority["samples"])):
            raise RuntimeError("Canary did not audit native-resolution priority at actual refinement")
        if (stats["peak_count"] > CEILING or audit["algorithmic_point_cap"] or
                audit["teacher_cache"]["validation_reporting_intentionally_in_training"] != plan["evaluation_images_intentionally_in_training"]):
            raise RuntimeError("Canary resource/exposure policy differs")
        rows.append(dict(task=task, audit_sha256=sha(output / "component_audit.json"),
                         final_gaussians=audit["final_gaussians"], seconds=audit["seconds"]))
    return dict(passed=True, rows=rows, no_quality_based_selection=True,
                matched_initial_states=True, reporting_test_scored=False)


def sbatch(stage, name, gpu=False, array=None, dependency=None):
    (stage / "logs").mkdir(exist_ok=True)
    command = ["sbatch", "--parsable", "--account=ml_at_uva", "--partition=" + ("gpu" if gpu else "standard"),
        "--cpus-per-task=" + ("4" if gpu else "2"), "--mem=" + ("32G" if gpu else "16G"),
        "--time=" + ("00:10:00" if name == "canary" else "01:00:00" if gpu else "00:20:00"),
        "--job-name=fsgr_attention_" + name, "--output=" + str(stage / "logs" / f"{name}_%A_%a.out"),
        "--error=" + str(stage / "logs" / f"{name}_%A_%a.err")]
    if gpu:
        command += ["--constraint=a6000", "--gres=gpu:1"]
    if array:
        command += ["--array=" + array]
    if dependency:
        command += ["--dependency=" + dependency, "--kill-on-invalid-dep=yes"]
    command += [str(stage / f"{name}.sh")]
    job = subprocess.check_output(command, text=True).strip().split(";")[0]
    if not job.isdigit():
        raise RuntimeError("Unexpected Slurm job receipt")
    return dict(job_id=job, command=command)


def submit(path):
    plan, receipt = checked(path)
    if receipt["jobs"]:
        raise RuntimeError("Preserve existing submission")
    stage = Path(plan["stage"])
    receipt["jobs"]["canary"] = sbatch(stage, "canary", True,
        f'0-{len(plan["canary_tasks"])-1}%{plan["canary_concurrency"]}')
    receipt["status"] = "Ten correctness canaries submitted; full runs await all-pass gate"
    receipt["submitted_utc"] = datetime.datetime.now(datetime.timezone.utc).isoformat()
    write(stage / "execution.json", receipt)
    receipt["jobs"]["release"] = sbatch(stage, "release", dependency="afterany:" + receipt["jobs"]["canary"]["job_id"])
    write(stage / "execution.json", receipt)
    print(json.dumps(receipt, indent=2))


def verify(path, release=False):
    plan, receipt = checked(path)
    stage = Path(plan["stage"])
    try:
        result = canary_gate(plan)
    except Exception as error:
        write(stage / "CANARIES_FAILED.json", dict(passed=False, error=repr(error), full_released=False))
        raise
    write(stage / "CANARIES_PASSED.json", result)
    if release:
        if "full" in receipt["jobs"]:
            raise RuntimeError("Full attention cohort was already submitted")
        receipt["jobs"]["full"] = sbatch(stage, "full", True,
            f'0-{len(plan["tasks"])-1}%{plan["full_concurrency"]}')
        receipt["status"] = f'All{len(plan["canary_tasks"])}canaries passed;{len(plan["tasks"])}fixed30k trials submitted; no quality selection'
        write(stage / "execution.json", receipt)
        receipt["jobs"]["collect"] = sbatch(stage, "collect", dependency="afterany:" + receipt["jobs"]["full"]["job_id"])
        write(stage / "execution.json", receipt)
    print(json.dumps(result, indent=2))


def worker(path, phase, index):
    plan, _ = checked(path)
    tasks = plan["canary_tasks"] if phase == "canary" else plan["tasks"]
    task = tasks[index]
    case = Path(task["case"])
    output = case / (("canary_" if phase == "canary" else "") + task["arm"])
    if phase == "full" and not read(Path(plan["stage"]) / "CANARIES_PASSED.json")["passed"]:
        raise RuntimeError("Full attention trial requires successful correctness gate")
    scripts = Path(plan["stage"]) / "source/scripts"
    command = [PYTHON, str(scripts / "run_global_attention_ablation.py"), "--run-dir", str(case), "--arm", task["arm"]]
    if phase == "canary":
        command += ["--canary"]
    try:
        subprocess.run(command, check=True)
        if phase == "full":
            subprocess.run([PYTHON, str(scripts / "validate_depth_control.py"), str(case), task["arm"]], check=True)
            subprocess.run([METRIC_PYTHON, str(scripts / "paper1_v2_dreamsim.py"),
                            "--evaluation", str(output / "validation")], check=True)
    except BaseException as error:
        write(output / "WORKER_FAILURE.json", dict(task=task, phase=phase, error=repr(error),
            no_quality_based_stopping=True, automatic_retry=False, reporting_test_scored=False))
        raise


def collect(path):
    plan, _ = checked(path)
    rows = []
    for task in plan["tasks"]:
        output = Path(task["case"]) / task["arm"]
        failures = {name: read(output / name) for name in ["RESOURCE_FAILURE.json", "EXECUTION_FAILURE.json", "WORKER_FAILURE.json"] if (output / name).exists()}
        row = dict(task=task, status="missing_or_interrupted", failures=failures)
        if failures:
            row["status"] = "resource_failure" if "RESOURCE_FAILURE.json" in failures else "execution_or_evaluation_failure"
        audit_file, metric_file = output / "component_audit.json", output / "validation/metrics_dreamsim.json"
        if audit_file.exists():
            audit = read(audit_file)
            row.update(audit_sha256=sha(audit_file), final_gaussians=audit["final_gaussians"],
                       seconds=audit["seconds"], peak_allocated_bytes=audit["peak_allocated_bytes"],
                       priority_audit=audit["statistics"]["priority_audit"])
            if audit["status"] != "passed" or audit["iterations"] != 30000 or audit["reporting_test_scored"]:
                raise RuntimeError("Completed run violates the frozen attention design")
            if metric_file.exists():
                metric = read(metric_file)
                if metric["num_images"] != plan["validation_count"] or metric["reporting_test_scored"]:
                    raise RuntimeError("Unexpected image set in attention validation")
                row.update(status="complete" if not failures else "complete_with_recorded_failure",
                           aggregate=metric["aggregate"], per_image=metric["per_image"],
                           validation_metric_sha256=sha(metric_file))
            elif not failures:
                row["status"] = "validation_missing_or_failed"
        rows.append(row)
    comparisons = []
    for row in rows:
        if row["status"] != "complete" or row["task"]["arm"] in ["native", "disabled"]:
            continue
        for control in ["native", "disabled", "magnitude_adc", "shifted_attention_adc", "error_adc", "shifted_attention_error_adc"]:
            ref = next((r for r in rows if r["task"]["seed"] == row["task"]["seed"] and r["task"]["arm"] == control and r["status"] == "complete"), None)
            if ref is None or control == row["task"]["arm"]:
                continue
            by_stem = {v["image_stem"]: v for v in ref["per_image"]}
            deltas = [{"image_stem": v["image_stem"], "dreamsim_delta": v["dreamsim"] - by_stem[v["image_stem"]]["dreamsim"]} for v in row["per_image"]]
            comparisons.append(dict(seed=row["task"]["seed"], arm=row["task"]["arm"], control=control,
                dreamsim_mean_delta=row["aggregate"]["dreamsim"] - ref["aggregate"]["dreamsim"], per_view=deltas,
                gaussian_delta=row["final_gaussians"] - ref["final_gaussians"]))
    result = dict(status="complete" if all(row["status"] == "complete" for row in rows) else "partial_with_failures_preserved",
        rows=rows, paired_comparisons=comparisons, reporting_test_scored=False,
        evaluation_images_intentionally_in_training=plan["evaluation_images_intentionally_in_training"],
        independent_validation=not plan["evaluation_images_intentionally_in_training"],
        automatic_method_promotion=False, significance_claim=False,
        source_sha256=plan["source_sha256"], plan_sha256=sha(path))
    write(Path(plan["stage"]) / "ATTENTION_ABLATION_RESULTS.json", result)
    print(json.dumps({"status": result["status"], "completed": sum(row["status"] == "complete" for row in rows), "expected": len(rows)}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--submit", action="store_true")
    parser.add_argument("--repo", type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument("--stage", type=Path, default=Path("/scratch/qzf7nj/wriva/fsgr_research/20261028_t02_global_attention_ablation_v1"))
    parser.add_argument("--cache-manifest", type=Path)
    parser.add_argument("--canary-concurrency", type=int, default=3)
    parser.add_argument("--full-concurrency", type=int, default=6)
    parser.add_argument("--arms", nargs="+", choices=list(ARMS))
    parser.add_argument("--plan", type=Path)
    parser.add_argument("--phase", choices=["canary", "full", "verify", "collect"])
    parser.add_argument("--task", type=int)
    parser.add_argument("--release-full", action="store_true")
    args = parser.parse_args()
    if args.prepare:
        if args.cache_manifest is None:
            parser.error("--prepare requires --cache-manifest")
        args.plan = prepare(args.repo.resolve(), args.stage, args.cache_manifest.resolve(), args.canary_concurrency, args.full_concurrency, args.arms)
    if args.submit:
        submit(args.plan)
    elif args.phase == "verify":
        verify(args.plan, args.release_full)
    elif args.phase == "collect":
        collect(args.plan)
    elif args.task is not None:
        worker(args.plan, args.phase, args.task)
