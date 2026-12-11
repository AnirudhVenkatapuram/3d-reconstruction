"""Target-included sparse-context recreation native baselines, separate from H.

The fixed15 evaluation identities are intentionally observed by student and
single-image teacher. These experiments test fewer additional context images;
their validation metrics are not independent missing-view measurements.
"""
import argparse
import copy
import json
from pathlib import Path
import shlex
import shutil
import subprocess

import prepare_validation_budget_pilot as shared

TAG = "20261028_wriva_recreation_budget_pilot_v2"


def subset_recreation_pack(stage, parent_spec, budget):
    parent = Path(parent_spec["pack"])
    data = shared.read(parent / "transforms.json")
    master_path = parent.parents[1] / "master_split.json"
    master = shared.read(master_path)
    order = master["pool_fps_order"]
    count = (len(order) * budget + 99) // 100
    targets = data["val_filenames"] + data["test_filenames"]
    assert len(order) == 85 and len(set(targets)) == 15
    assert set(order).isdisjoint(targets)
    assert set(order + targets) == set(data["train_filenames"])
    selected = order[:count]
    train = set(selected + targets)
    pack = stage / "packs" / str(budget)
    pack.mkdir(parents=True)
    reduced = copy.deepcopy(data)
    reduced["frames"] = [frame for frame in data["frames"] if frame["file_path"] in train]
    reduced["train_filenames"] = sorted(train)
    for name in train:
        target = pack / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.symlink_to(parent / name)
    shared.write(pack / "transforms.json", reduced)
    base = {key: value for key, value in data.items() if key not in ["frames", "train_filenames", "val_filenames", "test_filenames"]}
    for split in ["train", "val", "test"]:
        shared.write(pack / ("transforms_" + split + ".json"), dict(base, frames=[frame for frame in reduced["frames"] if frame["file_path"] in reduced[split + "_filenames"]]))
    cache_parent = Path(parent_spec["feature_cache_dir"])
    provenance = shared.read(cache_parent / "provenance.json")
    assert provenance["train_only"] and provenance["single_image_context"]
    assert set(provenance["input_sha256"]) == set(data["train_filenames"])
    cache = stage / "caches" / str(budget)
    cache.mkdir(parents=True)
    index = shared.read(cache_parent / "index.json")
    stems = {Path(name).stem for name in train}
    index["entries"] = [entry for entry in index["entries"] if entry["stem"] in stems]
    assert {entry["stem"] for entry in index["entries"]} == stems
    for entry in index["entries"]:
        (cache / entry["npz"]).symlink_to(cache_parent / entry["npz"])
    shared.write(cache / "index.json", index)
    provenance.update(pack=str(pack), transforms_sha256=shared.sha(pack / "transforms.json"),
        input_sha256={name: provenance["input_sha256"][name] for name in sorted(train)},
        cache_sha256={entry["npz"]: shared.sha(cache / entry["npz"]) for entry in index["entries"]},
        evaluation_images_intentionally_in_training=True,
        subset_derivation=dict(parent_cache=str(cache_parent), parent_provenance_sha256=shared.sha(cache_parent / "provenance.json"), independent_single_image_reuse_only=True, geometry_multiview_cache_reused=False))
    provenance["cache_sha256"]["index.json"] = shared.sha(cache / "index.json")
    shared.write(cache / "provenance.json", provenance)
    assert reduced["val_filenames"] == data["val_filenames"] and reduced["test_filenames"] == data["test_filenames"]
    original_frames = {frame["file_path"]: frame for frame in data["frames"]}
    assert all(frame == original_frames[frame["file_path"]] for frame in reduced["frames"])
    assert all(shared.sha(pack / name) == shared.sha(parent / name) for name in train)
    shared.write(pack / "subset_audit.json", dict(budget_percent=budget, additional_context_count=count,
        training_count=len(train), training_fps_prefix=selected, intentionally_included_target_filenames=targets,
        teacher_and_student_both_include_all15_targets=True, validation_count=5, reporting_count=10,
        fixed_target_cameras_pixels_identical=True, master_split=str(master_path), master_split_sha256=shared.sha(master_path),
        parent_pack=str(parent), parent_transforms_sha256=shared.sha(parent / "transforms.json"),
        claim_scope="Fewer additional context images for recreation of observed targets; not missing-view sample efficiency"))
    return pack, cache


def prepare(stage, repo):
    if stage.exists():
        raise RuntimeError("Preserve existing recreation stage")
    stage.mkdir(parents=True)
    shutil.copytree(shared.ORIGINAL / "source", stage / "source", ignore=shutil.ignore_patterns("__pycache__"))
    shared.derived_sources(stage / "source")
    for path in [Path(__file__), Path(shared.__file__)]:
        shutil.copy2(path, stage / "source/scripts" / path.name)
    source_hashes = {str(path.relative_to(stage / "source")): shared.sha(path) for path in (stage / "source").rglob("*") if path.is_file()}
    parent = shared.read(shared.ORIGINAL / "cases/reconstruction/spec.json")
    cases = {}
    for budget in [50, 25]:
        pack, cache = subset_recreation_pack(stage, parent, budget)
        name = "budget" + str(budget)
        case = stage / "cases" / name
        case.mkdir(parents=True)
        (case / "source").symlink_to(stage / "source", target_is_directory=True)
        spec = copy.deepcopy(parent)
        spec.update(tag=TAG, pack=str(pack), feature_cache_dir=str(cache), source_sha256=source_hashes,
            arms=shared.arms(), full_steps=30000, capture_budget_percent=budget,
            evaluation_images_intentionally_in_training=True, independent_validation=False,
            heldout_teacher_excludes_validation_reporting=False,
            selection_scope="Observed-view recreation, no independent validation tuning claim")
        spec["input_sha256"] = {path: digest for path, digest in parent["input_sha256"].items() if not path.endswith("/transforms.json") and not path.endswith("/provenance.json")}
        spec["input_sha256"].update({str(pack / "transforms.json"): shared.sha(pack / "transforms.json"), str(cache / "provenance.json"): shared.sha(cache / "provenance.json")})
        shared.write(case / "spec.json", spec)
        cases[name] = str(case)
    plan = dict(tag=TAG, stage=str(stage), cases=cases, source_sha256=source_hashes,
        case_spec_sha256={name: shared.sha(Path(path) / "spec.json") for name, path in cases.items()},
        tasks=[dict(case="budget50", arm="native"), dict(case="budget25", arm="native")],
        gpu="NVIDIA RTX A6000", account="ml_at_uva", training_seed=42, updates=30000, concurrency=1,
        evaluation_images_intentionally_in_training=True, training_counts={"50":58,"25":37},
        teacher_training_counts={"50":58,"25":37}, validation_count=5, reporting_count=10,
        reporting_test_scored=False, independent_validation=False, no_quality_early_stopping=True,
        selected_fsgr_budget_jobs_submitted=False, resource_stop_gaussians=5000000,
        equivalence_margin=None, positive_method_claim=False,
        scope="Fewer additional context images to recreate observed views; all15 targets intentionally seen by teacher/student; no missing-view/independent-validation claim")
    shared.write(stage / "PLAN.json", plan)
    shell = "#!/bin/bash\nset -euo pipefail\nmodule load gcc/11.4.0\nmodule load cuda/12.8.0\n"
    shell += "export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 MAX_JOBS=4 HF_HUB_OFFLINE=1\n"
    shell += "export PATH=/home/qzf7nj/.conda/envs/ns2/bin:\"${PATH}\"\nexport TORCH_CUDA_ARCH_LIST='8.0;8.6'\n"
    shell += "export TORCH_EXTENSIONS_DIR=/scratch/qzf7nj/wriva/paper1_v2/torch_extensions_cuda128\n"
    shell += "export PYTHONPATH=" + shlex.quote(str(stage / "source/python")) + "\n"
    shell += shlex.join([shared.PYTHON, str(stage / "source/scripts/prepare_validation_budget_pilot.py"), "--plan", str(stage / "PLAN.json"), "--worker"]) + ' "$SLURM_ARRAY_TASK_ID"\n'
    (stage / "pilot.sh").write_text(shell)
    shared.write(stage / "execution.json", dict(status="prepared", plan_sha256=shared.sha(stage / "PLAN.json"), batch_sha256=shared.sha(stage / "pilot.sh"), jobs={}))
    (repo.parents[1] / "local_artifacts/fsgr_research" / TAG).symlink_to(stage, target_is_directory=True)
    shared.verify(stage / "PLAN.json")
    return stage / "PLAN.json"


def submit(plan_path):
    plan, receipt = shared.verify(plan_path)
    assert not receipt["jobs"]
    stage = Path(plan["stage"])
    (stage / "logs").mkdir()
    command = ["sbatch", "--parsable", "--account=ml_at_uva", "--partition=gpu", "--constraint=a6000", "--gres=gpu:1", "--cpus-per-task=4", "--mem=32G", "--time=02:00:00", "--array=0-1%1", "--job-name=fsgr_recreate_budget", "--output=" + str(stage / "logs/pilot_%A_%a.out"), "--error=" + str(stage / "logs/pilot_%A_%a.err"), str(stage / "pilot.sh")]
    job = subprocess.check_output(command, text=True).strip().split(";")[0]
    assert job.isdigit()
    receipt["jobs"]["native_budget"] = dict(job_id=job, command=command)
    receipt["status"] = "Submitted2 target-included native30k sparse-context recreation baselines"
    shared.write(stage / "execution.json", receipt)
    print(json.dumps(receipt, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--submit", action="store_true")
    parser.add_argument("--plan", type=Path)
    parser.add_argument("--stage", type=Path, default=shared.ROOT / TAG)
    parser.add_argument("--repo", type=Path, default=Path(__file__).resolve().parents[2])
    args = parser.parse_args()
    if args.prepare:
        args.plan = prepare(args.stage, args.repo)
    if args.submit:
        submit(args.plan)
