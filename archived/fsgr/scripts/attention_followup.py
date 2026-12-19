"""Frozen held-out attention placement controls and a small strength sweep.

Uses the existing audited 85-image runner and references its prespecified
native/disabled/attention baselines. No model implementation is changed.
"""
import argparse
import copy
import datetime
import importlib.util
import json
from pathlib import Path
import shlex
import shutil
import subprocess

from run_global_attention_ablation import read, sha, validate_cache, write
from submit_global_attention_ablation import checked, canary_gate, validate_manifest

PYTHON = "/home/qzf7nj/.conda/envs/ns2/bin/python"
METRIC_PYTHON = "/scratch/qzf7nj/conda/envs/fsgr_dreamsim_recovery/bin/python"
PARENT = Path("/scratch/qzf7nj/wriva/fsgr_research/20261028_t02_heldout_attention_ablation_v1")
ARMS = {
    "shifted_attention_adc": dict(weighted=False, density=.25, beta=0., native=False, map_kind="shuffled_attention"),
    "magnitude_adc": dict(weighted=False, density=.25, beta=0., native=False, map_kind="magnitude"),
    "uniform_adc": dict(weighted=False, density=.25, beta=0., native=False, map_kind="uniform"),
    "template_adc": dict(weighted=False, density=.25, beta=0., native=False, map_kind="leave_one_map_out_template"),
    "attention_l0125": dict(weighted=False, density=.125, beta=0., native=False, map_kind="attention"),
    "attention_l05": dict(weighted=False, density=.5, beta=0., native=False, map_kind="attention"),
}


def template_maps(maps):
    """Yield uniform and leave-one-map-out rank templates on the same grid.

    This excludes the current guide map, not the image from other VGGT source
    contexts. Every source RGB is still restricted to the student training pool.
    """
    import numpy as np
    if len(maps) < 2:
        raise ValueError("Template control needs at least two training maps")
    shape = next(iter(maps.values())).shape
    total = np.zeros(shape, dtype=np.float64)
    for values in maps.values():
        if (values.shape != shape or values.ndim != 2 or not np.isfinite(values).all()
                or values.min() < 0 or values.max() > 1):
            raise ValueError("Expected finite aligned guide maps in [0,1]")
        total += values.astype(np.float64)
    for stem, values in sorted(maps.items()):
        mean = (total - values.astype(np.float64)) / (len(maps) - 1)
        _, inverse, counts = np.unique(mean.ravel(), return_inverse=True, return_counts=True)
        mid = (np.cumsum(counts) - .5 * counts) / mean.size
        rank = mid[inverse].reshape(shape).astype(np.float16)
        yield stem, np.full(shape, .5, dtype=np.float16), rank


def derived_caches(stage, manifest):
    import numpy as np
    parent = Path(manifest["maps"]["attention"]["path"])
    provenance = read(parent / "provenance.json")
    index = read(parent / "index.json")
    maps = {}
    for e in index["entries"]:
        with np.load(parent / e["npz"]) as z:
            maps[e["stem"]] = z["saliency"].copy()
    destinations = {name: stage / "guides" / name for name in ["uniform", "leave_one_map_out_template"]}
    for cache in destinations.values():
        cache.mkdir(parents=True)
    for stem, uniform, template in template_maps(maps):
        for kind, values in [("uniform", uniform), ("leave_one_map_out_template", template)]:
            np.savez_compressed(destinations[kind] / (stem + ".npz"), saliency=values,
                                image_h=np.int32(518), image_w=np.int32(518), patch_size=np.int32(14))
    for kind, cache in destinations.items():
        write(cache / "index.json", index)
        p = copy.deepcopy(provenance)
        p.update(map_kind=kind, cyclic_shifts={},
                 cache_sha256={q.name: sha(q) for q in cache.iterdir() if q.is_file()},
                 guide_formation=dict(source_attention_cache=str(parent),
                    source_provenance_sha256=sha(parent / "provenance.json"),
                    derivation_script_sha256=sha(Path(__file__)),
                    source_extraction_context_size=4,
                    maps_aggregated_per_image=0 if kind == "uniform" else len(maps) - 1,
                    source_map_stems=sorted(maps), excludes_current_map=kind != "uniform",
                    excludes_current_RGB_from_other_teacher_contexts=False,
                    method="constant0.5" if kind == "uniform" else "float64 mean of other84 stored rank maps, then tie-aware pixel midrank",
                    all_derived_inputs_student_training_only=True,
                    important_region_annotation=False))
        write(cache / "provenance.json", p)
        validate_cache(manifest["pack"], cache)
    return destinations


def prepare(repo, stage, arm_table=None, entry_script=None, extra_sources=None, study_metadata=None, parent_stage=None):
    parent = PARENT if parent_stage is None else Path(parent_stage)
    if stage.exists():
        raise RuntimeError("Preserve existing follow-up stage")
    parent_plan, _ = checked(parent / "PLAN.json")
    capture = parent_plan.get("capture", "t02")
    expected_training = {"t02": 85, "t04": 255}.get(capture)
    if parent_plan["protocol"] != "heldout" or expected_training is None or parent_plan["training_count"] != expected_training:
        raise RuntimeError("Expected a frozen t02/t04 held-out reference experiment")
    training_count = expected_training
    validation_count = parent_plan.get("validation_count", 5)
    reporting_count = parent_plan.get("reporting_count", 10)
    if (validation_count, reporting_count) != ((5, 10) if capture == "t02" else (15, 30)):
        raise RuntimeError("Reference target counts differ from the declared capture")
    manifest, _ = validate_manifest(parent / "inputs/cache_manifest.json")
    arm_table = ARMS if arm_table is None else arm_table
    entry_script = Path(__file__) if entry_script is None else Path(entry_script)
    stage.mkdir(parents=True)
    stage = stage.resolve()
    source = stage / "source"
    shutil.copytree(parent / "source", source, ignore=shutil.ignore_patterns("__pycache__"))
    shutil.copy2(Path(__file__), source / "scripts/attention_followup.py")
    if entry_script.name != "attention_followup.py":
        shutil.copy2(entry_script, source / "scripts" / entry_script.name)
    for target, origin in (extra_sources or {}).items():
        destination = source / target
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(origin, destination)
    (stage / "inputs").mkdir()
    derived = derived_caches(stage, manifest)
    caches = {k: str(Path(v["path"]).resolve()) for k, v in manifest["maps"].items()}
    caches.update({k: str(v) for k, v in derived.items()})
    cache_audits = {k: validate_cache(manifest["pack"], Path(v)) for k, v in caches.items()}
    guide_manifest = dict(parent_manifest=str(parent / "inputs/cache_manifest.json"),
                          parent_manifest_sha256=sha(parent / "inputs/cache_manifest.json"),
                          map_paths=caches, map_provenance_sha256={k: sha(Path(v) / "provenance.json") for k, v in caches.items()},
                          training_count=training_count, reporting_test_scored=False,
                          evaluation_images_intentionally_in_training=False)
    write(stage / "inputs/cache_manifest.json", guide_manifest)
    shutil.copy2(parent / "PLAN.json", stage / "inputs/reference_plan.json")
    frozen = {str(p.relative_to(source)): sha(p) for p in source.rglob("*") if p.is_file()}
    cases = {}
    for seed, parent_case in parent_plan["cases"].items():
        case = stage / "cases" / ("seed" + seed)
        case.mkdir(parents=True)
        (case / "source").symlink_to(source, target_is_directory=True)
        spec = copy.deepcopy(read(Path(parent_case) / "spec.json"))
        spec.update(tag=stage.name, arms=arm_table, source_sha256=frozen,
                    canary_steps=(study_metadata or {}).get("canary_steps", 601),
                    cache_audit=cache_audits,
                    feature_cache_dirs={arm: caches[v["map_kind"]] for arm, v in arm_table.items()},
                    feature_cache_dir=caches["attention"],
                    cache_manifest=str(stage / "inputs/cache_manifest.json"),
                    derived_guides_may_aggregate_multiple_training_only_contexts=True,
                    selection_scope=f"Fixed {len(arm_table)}-arm validation-only follow-up; no reporting evaluation or automatic promotion")
        spec["input_sha256"].update({str(stage / "inputs/cache_manifest.json"): sha(stage / "inputs/cache_manifest.json"),
            str(parent / "PLAN.json"): sha(parent / "PLAN.json"),
            **{str(Path(v) / "provenance.json"): sha(Path(v) / "provenance.json") for v in caches.values()}})
        write(case / "spec.json", spec)
        cases[seed] = str(case)
    tasks = [dict(seed=int(seed), arm=arm, case=case) for seed, case in cases.items() for arm in arm_table]
    plan = dict(stage=str(stage), tag=stage.name, capture=capture, protocol="heldout", account="ml_at_uva",
        gpu="NVIDIA RTX A6000", cases=cases, arms=arm_table, tasks=tasks,
        canary_tasks=[t for t in tasks if t["seed"] == 42],
        canary_steps=601, full_steps=30000, canary_concurrency=3, full_concurrency=3,
        parent_stage=str(parent), parent_plan_sha256=sha(parent / "PLAN.json"),
        reference_full_job=read(parent / "execution.json")["jobs"]["full"]["job_id"],
        source_sha256=frozen, case_spec_sha256={k: sha(Path(v) / "spec.json") for k, v in cases.items()},
        cache_manifest_sha256=sha(stage / "inputs/cache_manifest.json"),
        training_count=training_count, validation_count=validation_count, reporting_count=reporting_count,
        evaluation_images_intentionally_in_training=False, independent_validation=True,
        reporting_test_scored=False, automatic_method_promotion=False,
        quality_stopping=False, resource_stop_gaussians=5000000, algorithmic_point_cap=False,
        primary_questions=["Does image-specific attention beat spatially shifted, leave-one-map-out template, uniform and magnitude allocation?",
                           "Does fixed .125 or .5 density strength improve over the original .25?"],
        reference_controls=["native", "disabled", "attention_adc"],
        analysis_rule="Retain every arm/seed/view/failure; fixed final30k; no best-seed substitution; three seeds one capture do not prove generality",
        confirmation_rule="Any validation-selected candidate must be locked before additional capture/seed/reporting confirmation",
        uniform_control="Same .25 modulation and constant.5 priority; tests generic threshold reduction, not exact final population matching",
        template_control="Mean other84 training guide maps then rank; excludes current map but source teacher contexts stay unchanged; no held-out RGB",
        original_model_source_changed=False, original_derived_runner_changed=False,
        registration_and_teacher_training_only=True)
    plan.update(study_metadata or {})
    write(stage / "PLAN.json", plan)
    base = "#!/bin/bash\nset -euo pipefail\nexport PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1\n"
    gpu = base + "module load gcc/11.4.0\nmodule load cuda/12.8.0\n"
    gpu += 'export PATH=/home/qzf7nj/.conda/envs/ns2/bin:"${PATH}"\n'
    gpu += "export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 MAX_JOBS=4 HF_HUB_OFFLINE=1 TORCH_CUDA_ARCH_LIST='8.0;8.6'\n"
    gpu += "export TORCH_EXTENSIONS_DIR=/scratch/qzf7nj/wriva/paper1_v2/torch_extensions_cuda128\n"
    gpu += "export PYTHONPATH=" + shlex.quote(str(source / "python")) + "\n"
    command = [PYTHON, str(source / "scripts" / entry_script.name), "--plan", str(stage / "PLAN.json"), "--phase"]
    for phase in ["canary", "full"]:
        (stage / (phase + ".sh")).write_text(gpu + shlex.join(command + [phase, "--task"]) + ' "$SLURM_ARRAY_TASK_ID"\n')
    for phase in ["verify", "collect"]:
        (stage / (phase + ".sh")).write_text(base + shlex.join(command + [phase]) + "\n")
    write(stage / "execution.json", dict(status="prepared_no_jobs", jobs={}, plan_sha256=sha(stage / "PLAN.json"),
          batch_sha256={p.name: sha(p) for p in stage.glob("*.sh")}))
    alias = repo.parents[1] / "local_artifacts/fsgr_research" / stage.name
    if alias.exists() or alias.is_symlink():
        raise RuntimeError("Preserve existing follow-up alias")
    alias.symlink_to(stage, target_is_directory=True)
    checked(stage / "PLAN.json")
    return stage / "PLAN.json"


def launch(stage, phase, gpu=False, array=None, dependency=None):
    (stage / "logs").mkdir(exist_ok=True)
    cmd = ["sbatch", "--parsable", "--account=ml_at_uva", "--partition=" + ("gpu" if gpu else "standard"),
           "--cpus-per-task=" + ("4" if gpu else "2"), "--mem=" + ("32G" if gpu else "16G"),
           "--time=" + ("00:10:00" if phase == "canary" else "01:00:00" if gpu else "00:20:00"),
           "--job-name=fsgr_attn_follow_" + phase,
           "--output=" + str(stage / "logs" / (phase + "_%A_%a.out")),
           "--error=" + str(stage / "logs" / (phase + "_%A_%a.err"))]
    if gpu:
        cmd += ["--constraint=a6000", "--gres=gpu:1"]
    if array:
        cmd += ["--array=" + array]
    if dependency:
        cmd += ["--dependency=" + dependency, "--kill-on-invalid-dep=yes"]
    cmd += [str(stage / (phase + ".sh"))]
    return dict(job_id=subprocess.check_output(cmd, text=True).strip(), command=cmd)


def submit(path):
    plan, receipt = checked(path)
    if receipt["jobs"]:
        raise RuntimeError("Follow-up already submitted")
    stage = Path(plan["stage"])
    receipt["jobs"]["canary"] = launch(stage, "canary", True, f'0-{len(plan["canary_tasks"])-1}%3')
    write(stage / "execution.json", receipt)
    receipt["jobs"]["verify"] = launch(stage, "verify", dependency="afterany:" + receipt["jobs"]["canary"]["job_id"])
    receipt.update(status="six_correctness_canaries_submitted", submitted_utc=datetime.datetime.now(datetime.timezone.utc).isoformat())
    write(stage / "execution.json", receipt)
    print(json.dumps({k: v["job_id"] for k, v in receipt["jobs"].items()}))


def run(path, phase, task_index):
    plan, _ = checked(path)
    task = plan["canary_tasks" if phase == "canary" else "tasks"][task_index]
    case = Path(task["case"])
    output = case / (("canary_" if phase == "canary" else "") + task["arm"])
    if phase == "full" and not read(Path(plan["stage"]) / "CANARIES_PASSED.json")["passed"]:
        raise RuntimeError("Full follow-up needs successful correctness canaries")
    scripts = case / "source/scripts"
    try:
        # Only the allowed parameter table is extended. The numerical adapter,
        # model, loss, data handling and existing derived runner are unchanged.
        spec = importlib.util.spec_from_file_location("_frozen_attention_adapter", scripts / "run_global_attention_ablation.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        module.ARMS = ARMS
        module.run(case, task["arm"], phase == "canary")
        if phase == "full":
            subprocess.run([PYTHON, str(scripts / "validate_depth_control.py"), str(case), task["arm"]], check=True)
            subprocess.run([METRIC_PYTHON, str(scripts / "paper1_v2_dreamsim.py"), "--evaluation", str(output / "validation")], check=True)
    except BaseException as error:
        write(output / "WORKER_FAILURE.json", dict(task=task, phase=phase, error=repr(error),
              reporting_test_scored=False, automatic_retry=False))
        raise


def verify(path):
    plan, receipt = checked(path)
    stage = Path(plan["stage"])
    try:
        result = canary_gate(plan)
        parent_state = read(Path(plan["parent_stage"]) / "cases/seed42/canary_native/initial_state_audit.json")
        for task in plan["canary_tasks"]:
            if read(Path(task["case"]) / ("canary_" + task["arm"]) / "initial_state_audit.json") != parent_state:
                raise RuntimeError("Follow-up initial state differs from the existing native control")
        result["matches_original_native_initial_state"] = True
    except Exception as error:
        write(stage / "CANARIES_FAILED.json", dict(passed=False, error=repr(error), full_released=False))
        raise
    if "full" in receipt["jobs"]:
        raise RuntimeError("Follow-up full runs already released")
    write(stage / "CANARIES_PASSED.json", result)
    receipt["jobs"]["full"] = launch(stage, "full", True, f'0-{len(plan["tasks"])-1}%3')
    write(stage / "execution.json", receipt)
    receipt["jobs"]["collect"] = launch(stage, "collect", dependency="afterany:" + receipt["jobs"]["full"]["job_id"] + ":" + plan["reference_full_job"])
    receipt["status"] = "all6canaries_passed_18fixed30k_runs_released"
    write(stage / "execution.json", receipt)
    print(json.dumps({k: v["job_id"] for k, v in receipt["jobs"].items()}))


def collect(path):
    from submit_global_attention_ablation import collect as collect_frozen
    plan, _ = checked(path)
    parent = Path(plan["parent_stage"])
    checked(parent / "PLAN.json")
    if sha(parent / "PLAN.json") != plan["parent_plan_sha256"]:
        raise RuntimeError("Reference experiment changed")
    collect_frozen(path)
    result = read(Path(plan["stage"]) / "ATTENTION_ABLATION_RESULTS.json")
    references = []
    for task in read(parent / "PLAN.json")["tasks"]:
        root = Path(task["case"]) / task["arm"]
        a, m = root / "component_audit.json", root / "validation/metrics_dreamsim.json"
        row = dict(task=task, status="missing_or_failed", failures={p.name: read(p) for p in root.glob("*FAILURE.json")})
        if a.exists() and m.exists():
            audit, metric = read(a), read(m)
            if audit["iterations"] != 30000 or audit["status"] != "passed" or metric["num_images"] != plan.get("validation_count", 5) or metric["reporting_test_scored"]:
                raise RuntimeError("Reference endpoint differs from the declared design")
            row.update(status="complete" if not row["failures"] else "complete_with_failure",
                       aggregate=metric["aggregate"], per_image=metric["per_image"],
                       gaussians=audit["final_gaussians"], seconds=audit["seconds"],
                       audit_sha256=sha(a), metric_sha256=sha(m))
        references.append(row)
    pairs = []
    for row in result["rows"]:
        if row["status"] != "complete":
            continue
        for control in plan["reference_controls"]:
            ref = next(r for r in references if r["task"]["seed"] == row["task"]["seed"] and r["task"]["arm"] == control)
            if ref["status"] != "complete":
                continue
            views = {r["image_stem"]: r for r in ref["per_image"]}
            deltas = []
            for v in row["per_image"]:
                r = views[v["image_stem"]]
                if r["ground_truth_sha256"] != v["ground_truth_sha256"]:
                    raise RuntimeError("Follow-up and reference score different target pixels")
                deltas.append(dict(stem=v["image_stem"], dreamsim_delta=v["dreamsim"] - r["dreamsim"]))
            pairs.append(dict(seed=row["task"]["seed"], arm=row["task"]["arm"], control=control,
                              dreamsim_delta=row["aggregate"]["dreamsim"] - ref["aggregate"]["dreamsim"], per_view=deltas))
    result.update(reference_rows=references, reference_paired_comparisons=pairs,
                  original_baselines_reused_by_prespecified_identity_not_quality=True,
                  significance_claim=False, automatic_method_promotion=False,
                  all_expected_endpoints_complete=all(r["status"] == "complete" for r in result["rows"] + references))
    write(Path(plan["stage"]) / "FOLLOWUP_RESULTS.json", result)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--prepare", action="store_true")
    ap.add_argument("--submit", action="store_true")
    ap.add_argument("--repo", type=Path, default=Path(__file__).resolve().parents[2])
    ap.add_argument("--stage", type=Path, default=Path("/scratch/qzf7nj/wriva/fsgr_research/20261028_t02_attention_followup_v1"))
    ap.add_argument("--plan", type=Path)
    ap.add_argument("--phase", choices=["canary", "full", "verify", "collect"])
    ap.add_argument("--task", type=int)
    args = ap.parse_args()
    if args.prepare:
        args.plan = prepare(args.repo.resolve(), args.stage)
    if args.submit:
        submit(args.plan)
    elif args.phase in {"canary", "full"}:
        run(args.plan, args.phase, args.task)
    elif args.phase == "verify":
        verify(args.plan)
    elif args.phase == "collect":
        collect(args.plan)
