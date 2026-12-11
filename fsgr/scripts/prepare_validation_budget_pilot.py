"""Freeze validation-only 3k component screening and spatial 50/25% native pilots.

Original cohort sources are copied, never edited. The explicit derived runner
changes only parameter routing, fixed iteration/checkpoint counts, and labels.
No controller promotes a candidate or evaluates reporting/test views.
"""
import argparse
import copy
import datetime
import hashlib
import json
import math
from pathlib import Path
import shlex
import shutil
import subprocess
import sys

TAG = "20261028_wriva_validation_budget_pilot_v1"
PYTHON = "/home/qzf7nj/.conda/envs/ns2/bin/python"
METRIC_PYTHON = "/scratch/qzf7nj/conda/envs/fsgr_dreamsim_recovery/bin/python"
ROOT = Path("/sfs/weka/scratch/qzf7nj/wriva/fsgr_research")
ORIGINAL = ROOT / "20261028_wriva_original_components_v2"


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path, value):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(value, indent=2) + "\n")


def replace_once(text, old, new):
    if text.count(old) != 1:
        raise RuntimeError("Derived-source replacement is not unique: " + old)
    return text.replace(old, new)


def derived_sources(source):
    runner = source / "scripts/run_canonical_components.py"
    text = runner.read_text()
    edits = [
        ('knobs = ARMS[arm]', 'knobs = spec["arms"][arm]'),
        ('config.saliency_l1_lambda = 1.', 'config.saliency_l1_lambda = knobs.get("saliency_l1_lambda", 1.)'),
        ('iterations = spec["canary_steps"] if canary else 30000', 'iterations = spec["canary_steps"] if canary else spec["full_steps"]'),
        ('config.steps_per_save = 100 if canary else 1000', 'config.steps_per_save = 100 if canary else min(1000, spec["full_steps"])'),
    ]
    for old, new in edits:
        text = replace_once(text, old, new)
    target = source / "scripts/run_validation_budget_components.py"
    target.write_text(text)
    validator = (source / "scripts/validate_depth_control.py").read_text()
    validator = replace_once(validator, "def configure(config):config.load_step=29999;return config", "expected_step=spec['full_steps']-1\n    def configure(config):config.load_step=expected_step;return config")
    validator = replace_once(validator, "if step!=29999:", "if step!=expected_step:")
    (source / "scripts/validate_validation_budget.py").write_text(validator)
    write(source / "DERIVATION.json", dict(parent=str(ORIGINAL / "source"),
          parent_runner_sha256=sha(runner), runner_replacements=edits,
          validator_replacements="Load and assert declared full_steps-1; unchanged validation-only pixels/poses/metrics"))


def subset_pack(stage, parent_spec, budget):
    parent = Path(parent_spec["pack"])
    master_path = parent.parents[1] / "master_split.json"
    master = read(master_path)
    data = read(parent / "transforms.json")
    count = math.ceil(len(data["train_filenames"]) * budget / 100)
    order = master["pool_fps_order"]
    assert set(order) == set(data["train_filenames"]) and len(order) == 85
    selected = order[:count]
    pack = stage / "packs" / str(budget)
    pack.mkdir(parents=True)
    union = set(selected + data["val_filenames"] + data["test_filenames"])
    reduced = copy.deepcopy(data)
    reduced["frames"] = [frame for frame in data["frames"] if frame["file_path"] in union]
    reduced["train_filenames"] = sorted(selected)
    for name in union:
        target = pack / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.symlink_to(parent / name)
    write(pack / "transforms.json", reduced)
    base = {key: value for key, value in reduced.items() if key not in ["frames", "train_filenames", "val_filenames", "test_filenames"]}
    for split in ["train", "val", "test"]:
        write(pack / ("transforms_" + split + ".json"), dict(base, frames=[frame for frame in reduced["frames"] if frame["file_path"] in reduced[split + "_filenames"]]))
    parent_cache = Path(parent_spec["feature_cache_dir"])
    provenance = read(parent_cache / "provenance.json")
    assert provenance["single_image_context"] and provenance["train_only"]
    cache = stage / "caches" / str(budget)
    cache.mkdir(parents=True)
    index = read(parent_cache / "index.json")
    stems = {Path(name).stem for name in selected}
    index["entries"] = [entry for entry in index["entries"] if entry["stem"] in stems]
    for entry in index["entries"]:
        (cache / entry["npz"]).symlink_to(parent_cache / entry["npz"])
    write(cache / "index.json", index)
    provenance["pack"] = str(pack)
    provenance["transforms_sha256"] = sha(pack / "transforms.json")
    provenance["input_sha256"] = {name: provenance["input_sha256"][name] for name in sorted(selected)}
    provenance["cache_sha256"] = {entry["npz"]: sha(cache / entry["npz"]) for entry in index["entries"]}
    provenance["cache_sha256"]["index.json"] = sha(cache / "index.json")
    provenance["subset_derivation"] = dict(parent_cache=str(parent_cache), parent_provenance_sha256=sha(parent_cache / "provenance.json"), independent_single_image_reuse_only=True, geometry_multiview_cache_reused=False)
    write(cache / "provenance.json", provenance)
    audit = dict(budget_percent=budget, training_count=count, training_fps_prefix=selected,
                 master_split=str(master_path), master_split_sha256=sha(master_path),
                 parent_pack=str(parent), parent_transforms_sha256=sha(parent / "transforms.json"),
                 transforms_sha256=sha(pack / "transforms.json"), validation_count=len(data["val_filenames"]),
                 reporting_count=len(data["test_filenames"]), validation_reporting_unchanged=True,
                 supplied_poses_unchanged=True, teacher_and_student_training_counts_equal=True,
                 initialization="Native fixed random50k; no COLMAP, geometry prior, or context images")
    # Reject any accidental evaluation camera or byte changes before jobs exist.
    assert reduced["val_filenames"] == data["val_filenames"]
    assert reduced["test_filenames"] == data["test_filenames"]
    original_frames = {frame["file_path"]: frame for frame in data["frames"]}
    assert all(frame == original_frames[frame["file_path"]] for frame in reduced["frames"])
    assert all(sha(pack / name) == sha(parent / name) for name in union)
    write(pack / "subset_audit.json", audit)
    return pack, cache


def arms():
    return dict(native=dict(weighted=False, density=0., beta=0., native=True),
                disabled=dict(weighted=False, density=0., beta=0., native=False),
                **{f"feature_b{label}": dict(weighted=False, density=0., beta=value, native=False) for label, value in [("1e6", 1e-6), ("1e5", 1e-5), ("1e4", 1e-4)]},
                **{f"adc_l{label}": dict(weighted=False, density=value, beta=0., native=False) for label, value in [("025", .25), ("1", 1.)]},
                **{f"l1_l{label}": dict(weighted=True, density=0., beta=0., native=False, saliency_l1_lambda=value) for label, value in [("025", .25), ("05", .5)]})


def prepare(stage, repo):
    if stage.exists():
        raise RuntimeError("Preserve existing pilot stage")
    stage.mkdir(parents=True)
    shutil.copytree(ORIGINAL / "source", stage / "source", ignore=shutil.ignore_patterns("__pycache__"))
    derived_sources(stage / "source")
    shutil.copy2(Path(__file__), stage / "source/scripts" / Path(__file__).name)
    frozen = {str(path.relative_to(stage / "source")): sha(path) for path in (stage / "source").rglob("*") if path.is_file()}
    parent = read(ORIGINAL / "cases/heldout/spec.json")
    cases = {}
    for name, budget in [("screen100", 100), ("budget50", 50), ("budget25", 25)]:
        pack, cache = (Path(parent["pack"]), Path(parent["feature_cache_dir"])) if budget == 100 else subset_pack(stage, parent, budget)
        case = stage / "cases" / name
        case.mkdir(parents=True)
        (case / "source").symlink_to(stage / "source", target_is_directory=True)
        spec = copy.deepcopy(parent)
        spec.update(tag=TAG, pack=str(pack), feature_cache_dir=str(cache), arms=arms(), source_sha256=frozen,
                    full_steps=3000 if budget == 100 else 30000, canary_steps=601,
                    capture_budget_percent=budget, selection_scope="Exploratory validation only; no reporting evaluation or automatic promotion")
        # Preserve native package, teacher-weight and reference-init pins; replace only pack/cache pins.
        spec["input_sha256"] = {path: digest for path, digest in parent["input_sha256"].items() if not path.endswith("/transforms.json") and not path.endswith("/provenance.json")}
        spec["input_sha256"].update({str(pack / "transforms.json"): sha(pack / "transforms.json"), str(cache / "provenance.json"): sha(cache / "provenance.json")})
        write(case / "spec.json", spec)
        cases[name] = str(case)
    # Cheap controls execute before the three expensive feature candidates.
    screen_order = ["native", "disabled", "l1_l025", "l1_l05", "adc_l025", "adc_l1", "feature_b1e6", "feature_b1e5", "feature_b1e4"]
    tasks = [dict(case="budget50", arm="native"), dict(case="budget25", arm="native")] + [dict(case="screen100", arm=arm) for arm in screen_order]
    plan = dict(tag=TAG, stage=str(stage), cases=cases, tasks=tasks, source_sha256=frozen,
                case_spec_sha256={name: sha(Path(path) / "spec.json") for name, path in cases.items()},
                training_seed=42, gpu="NVIDIA RTX A6000", account="ml_at_uva", concurrency=1,
                screen_updates=3000, reduced_native_updates=30000, native_ADC_unchanged=True,
                original_beta_point1_untouched=True, no_full_cartesian_grid=True,
                beta_rationale="Default beta.1 RGB feature/photo gradient ratios2560–12360 motivated three lower decades; no validation quality inspected to choose grid",
                selection_rule="Rank complete screen candidates by ascending mean validation DreamSim; tie by ascending beta/density/L1lambda then arm name. This is exploratory priority only. Report all native and disabled paired per-view deltas, PSNR/SSIM/LPIPS, failures, count, runtime. No automatic30k promotion; baseline-parity and both-control review required. All-fail yields no qualified winner.",
                reporting_test_scored=False, quality_early_stopping=False,
                equivalence_margin=None, fewer_images_claim="Exploratory; no equivalence/noninferiority claim",
                selected_fsgr_budget_jobs_submitted=False, resource_stop_gaussians=5000000)
    write(stage / "PLAN.json", plan)
    shell = "#!/bin/bash\nset -euo pipefail\nmodule load gcc/11.4.0\nmodule load cuda/12.8.0\n"
    shell += "export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 MAX_JOBS=4 HF_HUB_OFFLINE=1\n"
    shell += "export PATH=/home/qzf7nj/.conda/envs/ns2/bin:\"${PATH}\"\nexport TORCH_CUDA_ARCH_LIST='8.0;8.6'\n"
    shell += "export TORCH_EXTENSIONS_DIR=/scratch/qzf7nj/wriva/paper1_v2/torch_extensions_cuda128\n"
    shell += "export PYTHONPATH=" + shlex.quote(str(stage / "source/python")) + "\n"
    shell += shlex.join([PYTHON, str(stage / "source/scripts" / Path(__file__).name), "--plan", str(stage / "PLAN.json"), "--worker"]) + ' "$SLURM_ARRAY_TASK_ID"\n'
    (stage / "pilot.sh").write_text(shell)
    write(stage / "execution.json", dict(status="prepared", plan_sha256=sha(stage / "PLAN.json"), batch_sha256=sha(stage / "pilot.sh"), jobs={}))
    alias = repo.parents[1] / "local_artifacts/fsgr_research" / TAG
    alias.symlink_to(stage, target_is_directory=True)
    verify(stage / "PLAN.json")
    return stage / "PLAN.json"


def verify(plan_path):
    plan = read(plan_path)
    stage = Path(plan["stage"])
    receipt = read(stage / "execution.json")
    assert sha(plan_path) == receipt["plan_sha256"]
    assert sha(stage / "pilot.sh") == receipt["batch_sha256"]
    for name, digest in plan["source_sha256"].items():
        assert sha(stage / "source" / name) == digest, name
    sys.path.insert(0, str(stage / "source/scripts"))
    from run_canonical_components import validate_cache
    for name, directory in plan["cases"].items():
        case = Path(directory)
        assert sha(case / "spec.json") == plan["case_spec_sha256"][name]
        spec = read(case / "spec.json")
        validate_cache(spec["pack"], spec["feature_cache_dir"])
        for path, digest in spec["input_sha256"].items():
            assert sha(path) == digest, path
    fifty = read(Path(plan["cases"]["budget50"]) / "spec.json")
    twentyfive = read(Path(plan["cases"]["budget25"]) / "spec.json")
    assert set(read(Path(twentyfive["pack"]) / "transforms.json")["train_filenames"]) < set(read(Path(fifty["pack"]) / "transforms.json")["train_filenames"])
    return plan, receipt


def worker(plan_path, index):
    plan, _ = verify(plan_path)
    task = plan["tasks"][index]
    case = Path(plan["cases"][task["case"]])
    # Import the derived runner explicitly, keeping the original frozen module untouched.
    import run_validation_budget_components as runner
    runner.ARMS = read(case / "spec.json")["arms"]
    runner.run(case, task["arm"])
    audit = read(case / task["arm"] / "component_audit.json")
    assert audit["iterations"] == read(case / "spec.json")["full_steps"]
    assert any(row["step"] == 600 for row in audit["statistics"]["refinement_events"])
    subprocess.run([PYTHON, str(case / "source/scripts/validate_validation_budget.py"), str(case), task["arm"]], check=True)
    subprocess.run([METRIC_PYTHON, str(case / "source/scripts/paper1_v2_dreamsim.py"), "--evaluation", str(case / task["arm"] / "validation")], check=True)


def submit(plan_path):
    plan, receipt = verify(plan_path)
    if receipt["jobs"]:
        raise RuntimeError("Preserve existing submission")
    stage = Path(plan["stage"])
    (stage / "logs").mkdir()
    command = ["sbatch", "--parsable", "--account=ml_at_uva", "--partition=gpu", "--constraint=a6000", "--gres=gpu:1", "--cpus-per-task=4", "--mem=32G", "--time=08:00:00", "--array=0-10%1", "--job-name=fsgr_valbudget", "--output=" + str(stage / "logs/pilot_%A_%a.out"), "--error=" + str(stage / "logs/pilot_%A_%a.err"), str(stage / "pilot.sh")]
    job = subprocess.check_output(command, text=True).strip().split(";")[0]
    assert job.isdigit()
    receipt.update(status="Submitted11 bounded validation/native-budget tasks; no FSGR budget or30k promotion", submitted_utc=datetime.datetime.now(datetime.timezone.utc).isoformat())
    receipt["jobs"]["pilot"] = dict(job_id=job, command=command)
    write(stage / "execution.json", receipt)
    print(json.dumps(receipt, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--submit", action="store_true")
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--worker", type=int)
    parser.add_argument("--plan", type=Path)
    parser.add_argument("--stage", type=Path, default=ROOT / TAG)
    parser.add_argument("--repo", type=Path, default=Path(__file__).resolve().parents[2])
    args = parser.parse_args()
    if args.prepare:
        args.plan = prepare(args.stage, args.repo)
    if args.submit:
        submit(args.plan)
    elif args.worker is not None:
        worker(args.plan, args.worker)
    elif args.verify:
        print(json.dumps(verify(args.plan)[0], indent=2))
