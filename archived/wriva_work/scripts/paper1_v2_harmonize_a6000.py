#!/usr/bin/env python3
"""Version a GPU-selected Paper1 cohort; preserve all existing scientific outputs.

Prepare immutable manifests/dispatch source, then submit one A6000 array with
aggregate concurrency three. Training/evaluation use the original frozen workers.
"""
from __future__ import annotations

import argparse
import collections
import copy
import datetime
import hashlib
import json
import math
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys

from paper1_v2_batch_env import DEFAULT_PYTHON, batch_environment

TARGET_GPU = "NVIDIA RTX A6000"
ARCH = "8.0;8.6"
EXTENSIONS = "/scratch/qzf7nj/wriva/paper1_v2/torch_extensions_cuda128"
TAG = "20261028_a6000_harmonization_v1"
AXES = ("cell_id", "scene", "budget", "track", "pose_source", "renderer", "seed",
        "iterations", "pack", "reference_pack", "scoring_filenames")


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(data, indent=2) + "\n")
    temporary.replace(path)


def source_check(snapshot):
    for name, digest in snapshot["sha256"].items():
        if sha(Path(snapshot["path"]) / name) != digest:
            raise RuntimeError("Frozen source changed: " + name)


def same_science(old, new):
    if any(old[key] != new[key] for key in AXES):
        raise RuntimeError("Scientific condition changed: " + old["cell_id"])
    # Every pre-existing cell field survives; only the selected output changes.
    if any(new[key] != value for key, value in old.items() if key != "output"):
        raise RuntimeError("Historical cell metadata changed: " + old["cell_id"])


def prepare(base_path, empty_path, stage):
    if stage.exists():
        raise RuntimeError("Preserve existing hardware cohort: " + str(stage))
    base, empty_template = read(base_path), read(empty_path)
    source_check(base["source_snapshot"])
    source_check(empty_template["source_snapshot"])
    cells = base["cells"]
    if len(cells) != 216 or len({cell["cell_id"] for cell in cells}) != 216:
        raise RuntimeError("Expected the completed 216-cell matrix")
    completed = read(base_path.parent / "results_v2/collection_status.json")
    if completed["source_manifest_sha256"] != sha(base_path) or completed["status_counts"] != {"complete": 216}:
        raise RuntimeError("Base manifest is not the completed current matrix")
    stage.mkdir(parents=True)
    stage = stage.resolve()
    source = stage / "dispatch_source"
    source.mkdir()
    for filename in [Path(__file__).name, "paper1_v2_batch_env.py"]:
        shutil.copy2(Path(__file__).parent / filename, source / filename)
    effective = copy.deepcopy(base)
    effective["run_tag"] = TAG
    ordinary, special, tasks, predecessor_rows = [], [], [], []
    image_hashes = {}
    for old, new in zip(cells, effective["cells"]):
        output = Path(old["output"])
        environment = read(output / "environment.json")
        metrics = output / "evaluation/metrics_dreamsim.json"
        if not metrics.is_file() or not (output / "training_complete.json").is_file():
            raise RuntimeError("Incomplete predecessor: " + old["cell_id"])
        preflight = read(output / "preflight.json")
        pack = Path(old["pack"])
        if sha(pack / "transforms.json") != preflight["transforms_sha256"]:
            raise RuntimeError("Predecessor pack changed: " + old["cell_id"])
        for image in preflight["images"]:
            path = (pack / image["file_path"]).resolve()
            if path not in image_hashes:
                image_hashes[path] = sha(path)
            if image_hashes[path] != image["sha256"]:
                raise RuntimeError("Predecessor pixels changed: " + str(path))
        selected = environment["gpu"] != TARGET_GPU
        provenance = dict(cell_id=old["cell_id"], selected_for_rerun=selected,
            predecessor_output=old["output"], predecessor_gpu=environment["gpu"],
            predecessor_environment_sha256=sha(output / "environment.json"),
            predecessor_metrics_sha256=sha(metrics), predecessor_preflight_sha256=sha(output / "preflight.json"),
            pack_transforms_sha256=preflight["transforms_sha256"],
            scientific_fields={key:old[key] for key in AXES})
        predecessor_rows.append(provenance)
        if selected:
            new["output"] = str(stage / "training" / old["cell_id"])
            new["hardware_harmonization"] = copy.deepcopy(provenance)
            same_science(old, new)
            if old["scene"] == "t04" and old["pose_source"] == "colmap":
                special.append(copy.deepcopy(new))
                tasks.append(dict(cell_id=old["cell_id"], budget=old["budget"], worker="empty_validation", worker_index=len(special)-1))
            else:
                index = sum(cell["pose_source"] == new["pose_source"] for cell in ordinary)
                ordinary.append(copy.deepcopy(new))
                tasks.append(dict(cell_id=old["cell_id"], budget=old["budget"], worker="ordinary", pose_source=new["pose_source"], worker_index=index))
        elif old != new:
            raise RuntimeError("Preserved A6000 cell changed")
    if len(ordinary) != 104 or len(special) != 1 or len(tasks) != 105:
        raise RuntimeError("Unexpected hardware-selected cohort counts")
    if special[0]["cell_id"] != "t04_75_heldout_colmap_splatfacto_seed44":
        raise RuntimeError("Unexpected empty-validation replacement")
    tasks.sort(key=lambda task: ({100:0, 90:1, 75:2}[task["budget"]], task["cell_id"]))
    if collections.Counter(task["budget"] for task in tasks) != {100:43, 90:31, 75:31}:
        raise RuntimeError("Unexpected budget membership")
    metadata = dict(tag=TAG, selection="predecessor environment.gpu != NVIDIA RTX A6000; scores not used",
        predecessor_manifest=dict(path=str(base_path.resolve()), sha256=sha(base_path)),
        preserved_count=111, replacement_count=105, target_gpu=TARGET_GPU,
        intended_cells=216, seeds=[42,43,44], concurrency=3,
        task_order="budget100 first, then90, then75; cell_id within budget",
        collection_policy="Separate hardware cohort; original completed scientific results remain immutable")
    effective["hardware_harmonization"] = metadata
    effective_path = stage / "effective_manifest.json"
    write(effective_path, effective)
    normal_manifest = copy.deepcopy(effective)
    normal_manifest["cells"] = ordinary
    normal_path = stage / "ordinary104.json"
    write(normal_path, normal_manifest)
    special_manifest = copy.deepcopy(empty_template)
    special_manifest["run_tag"] = TAG
    special_manifest["cells"] = special
    special_manifest["hardware_harmonization"] = metadata
    special_path = stage / "empty_validation1.json"
    write(special_path, special_manifest)
    baseline_audit = dict(metadata, predecessor_cells=predecessor_rows,
        gpu_counts=dict(collections.Counter(row["predecessor_gpu"] for row in predecessor_rows)),
        verification=dict(complete_predecessors=216, source_snapshots_verified=True,
            scientific_field_parity=True, historical_cell_fields_preserved=True,
            selection_uses_gpu_only=True, canonical_images_verified=len(image_hashes),
            replacement_outputs_new=True, original_outputs_untouched=True))
    audit_path = stage / "BASELINE_AUDIT.json"
    write(audit_path, baseline_audit)
    immutable = [effective_path, normal_path, special_path, audit_path, *source.iterdir()]
    dispatch = dict(schema_version=2, stage=str(stage), metadata=metadata, tasks=tasks,
        manifests=dict(effective=str(effective_path), ordinary=str(normal_path), empty_validation=str(special_path)),
        predecessor_snapshots=[base["source_snapshot"], empty_template["source_snapshot"]],
        immutable_files={str(path):sha(path) for path in immutable},
        results_directory=str(stage / "results"))
    dispatch_path = stage / "dispatch.json"
    write(dispatch_path, dispatch)
    shell = "#!/bin/bash\n" + batch_environment(DEFAULT_PYTHON)
    shell += "export TORCH_CUDA_ARCH_LIST='8.0;8.6'\n"
    shell += "export TORCH_EXTENSIONS_DIR=" + shlex.quote(EXTENSIONS) + "\n"
    shell += "export PAPER1_TCNN_PREFIX=/scratch/qzf7nj/wriva/paper1_v2/deps_tcnn_cuda128\n"
    shell += "export PAPER1_DREAMSIM_PYTHON=/scratch/qzf7nj/conda/envs/fsgr_dreamsim_recovery/bin/python\n"
    shell += "export MAX_JOBS=4\n"
    command = [DEFAULT_PYTHON, str(source / Path(__file__).name), "--dispatch", str(dispatch_path), "--worker-index"]
    (stage / "train_array.slurm").write_text(shell + shlex.join(command) + ' "$SLURM_ARRAY_TASK_ID"\n')
    collect = [DEFAULT_PYTHON, str(Path(base["source_snapshot"]["path"]) / "paper1_v2_collect.py"),
               "--manifest", str(effective_path), "--output", dispatch["results_directory"], "--validate-controls"]
    collect_shell = "#!/bin/bash\n" + batch_environment(DEFAULT_PYTHON)
    collect_shell += shlex.join([DEFAULT_PYTHON, str(source / Path(__file__).name), "--dispatch", str(dispatch_path), "--verify-complete"]) + "\n"
    collect_shell += shlex.join(collect) + "\n"
    (stage / "collect.slurm").write_text(collect_shell)
    receipt = dict(schema_version=2, account="ml_at_uva", tag=TAG, status="prepared", stage=str(stage),
        dispatch=str(dispatch_path), dispatch_sha256=sha(dispatch_path), baseline_manifest=str(base_path.resolve()),
        effective_manifest=str(effective_path), immutable_files=dispatch["immutable_files"],
        batch_script_sha256={name:sha(stage/name) for name in ["train_array.slurm", "collect.slurm"]},
        preserved_count=111, replacement_count=105, aggregate_concurrency=3,
        collect_command=collect, future_collection_script=str(stage/"collect.slurm"), jobs={})
    write(stage / "execution.json", receipt)
    return dispatch_path


def checked_dispatch(path):
    dispatch = read(path)
    receipt = read(Path(dispatch["stage"]) / "execution.json")
    if sha(path) != receipt["dispatch_sha256"]:
        raise RuntimeError("Dispatch manifest changed")
    for filename, digest in dispatch["immutable_files"].items():
        if sha(filename) != digest:
            raise RuntimeError("Immutable cohort input changed: " + filename)
    for snapshot in dispatch["predecessor_snapshots"]:
        source_check(snapshot)
    return dispatch, receipt


def validate_output(cell):
    out = Path(cell["output"])
    previous = Path(cell["hardware_harmonization"]["predecessor_output"])
    environment, old_environment = read(out/"environment.json"), read(previous/"environment.json")
    if environment["gpu"] != TARGET_GPU or environment["cuda_arch_list"] != ARCH:
        raise RuntimeError("Unexpected execution hardware/backend")
    if environment["torch_extensions_dir"] != EXTENSIONS:
        raise RuntimeError("Unexpected native extension directory")
    for key in ["packages", "sources", "nerf_implementation", "tcnn_build"]:
        if environment[key] != old_environment[key]:
            raise RuntimeError("Native environment changed: " + key)
    preflight = read(out / "preflight.json")
    if preflight["transforms_sha256"] != cell["hardware_harmonization"]["pack_transforms_sha256"]:
        raise RuntimeError("Pack changed during execution")
    for key in ["renderer", "pose_source", "track", "seed", "iterations"]:
        if preflight[key] != cell[key]:
            raise RuntimeError("Runtime condition changed: " + key)
    metrics = read(out / "evaluation/metrics_dreamsim.json")
    if metrics["step"] != 29999 or not metrics["per_image"]:
        raise RuntimeError("Incomplete native training/evaluation")
    if metrics["aggregate"]["dreamsim_type"] != "open_clip_vitb32" or metrics["aggregate"]["dreamsim_version"] != "0.2.1":
        raise RuntimeError("Primary metric changed")
    for row in metrics["per_image"]:
        if not all(math.isfinite(float(row[name])) for name in ["dreamsim", "psnr", "ssim", "lpips"]):
            raise RuntimeError("Nonfinite evaluation")
    old_metrics = read(previous / "evaluation/metrics_dreamsim.json")
    identities = lambda data: {row["image_stem"]:row["ground_truth_sha256"] for row in data["per_image"]}
    if identities(metrics) != identities(old_metrics):
        raise RuntimeError("Scoring coverage or reference pixels changed")
    import yaml
    original = yaml.load((previous / "requested_config.yml").read_text(), Loader=yaml.BaseLoader)
    current = yaml.load(Path(read(out/"training_complete.json")["config"]).read_text(), Loader=yaml.BaseLoader)
    original.pop("output_dir")
    current.pop("output_dir")
    if original != current:
        raise RuntimeError("Native recipe differs beyond output directory")
    if cell["renderer"] == "splatfacto" and read(out/"initialization.json") != read(previous/"initialization.json"):
        raise RuntimeError("Initial Gaussian tensors changed")
    if cell["renderer"] == "nerfacto" and "field.mlp_base.model" not in read(out/"runtime_backend.json")["native_modules"]:
        raise RuntimeError("Nerfacto native density backend absent")
    return dict(cell_id=cell["cell_id"], gpu=environment["gpu"],
        metrics_sha256=sha(out/"evaluation/metrics_dreamsim.json"), native_recipe_identical=True,
        native_environment_identical=True, scoring_identities_identical=True)


def worker(dispatch_path, index):
    dispatch, receipt = checked_dispatch(dispatch_path)
    import torch
    if not torch.cuda.is_available() or torch.cuda.get_device_name() != TARGET_GPU:
        raise RuntimeError("This cohort requires an allocated NVIDIA RTX A6000")
    if os.environ.get("TORCH_CUDA_ARCH_LIST") != ARCH or os.environ.get("TORCH_EXTENSIONS_DIR") != EXTENSIONS:
        raise RuntimeError("Native backend environment differs from original matrix")
    task = dispatch["tasks"][index]
    manifest = read(dispatch["manifests"][task["worker"]])
    cell = next(cell for cell in manifest["cells"] if cell["cell_id"] == task["cell_id"])
    out = Path(cell["output"])
    if out.exists():
        raise RuntimeError("Preserve existing output; version any retry: " + str(out))
    predecessor = Path(cell["hardware_harmonization"]["predecessor_output"])
    for name, field in [("environment.json", "predecessor_environment_sha256"),
                        ("preflight.json", "predecessor_preflight_sha256"),
                        ("evaluation/metrics_dreamsim.json", "predecessor_metrics_sha256")]:
        if sha(predecessor/name) != cell["hardware_harmonization"][field]:
            raise RuntimeError("Predecessor provenance changed")
    if sha(Path(cell["pack"])/"transforms.json") != cell["hardware_harmonization"]["pack_transforms_sha256"]:
        raise RuntimeError("Training pack changed")
    if task["worker"] == "ordinary":
        command = [DEFAULT_PYTHON, str(Path(manifest["source_snapshot"]["path"])/"paper1_v2_submit_matrix.py"),
            "--manifest", dispatch["manifests"]["ordinary"], "--worker-pose", task["pose_source"],
            "--worker-index", str(task["worker_index"])]
    else:
        command = [DEFAULT_PYTHON, str(Path(manifest["source_snapshot"]["path"])/"paper1_v2_empty_val_recovery.py"),
            "--manifest", dispatch["manifests"]["empty_validation"], "--worker", str(task["worker_index"])]
    audit_dir = Path(dispatch["stage"])/"worker_audits"
    write(audit_dir/(cell["cell_id"]+"_started.json"), dict(task=task, command=command,
        slurm_job_id=os.environ.get("SLURM_JOB_ID"), slurm_array_job_id=os.environ.get("SLURM_ARRAY_JOB_ID"),
        gpu=torch.cuda.get_device_name(), dispatch_sha256=receipt["dispatch_sha256"],
        gsplat_candidate_binary_sha256=sha(Path(EXTENSIONS)/"gsplat_cuda/gsplat_cuda.so")))
    try:
        subprocess.run(command, check=True)
        result = validate_output(cell)
    except Exception as error:
        write(audit_dir/(cell["cell_id"]+"_failed.json"), dict(error=repr(error), task=task))
        raise
    write(audit_dir/(cell["cell_id"]+"_complete.json"), result)
    print("A6000_HARMONIZED_CELL_COMPLETE", cell["cell_id"], flush=True)


def verify_complete(path):
    dispatch, _ = checked_dispatch(path)
    effective = read(dispatch["manifests"]["effective"])
    audits = []
    for cell in effective["cells"]:
        if read(Path(cell["output"])/"environment.json")["gpu"] != TARGET_GPU:
            raise RuntimeError("Incomplete hardware harmonization: " + cell["cell_id"])
        if "hardware_harmonization" in cell:
            audits.append(validate_output(cell))
        elif not (Path(cell["output"])/"evaluation/metrics_dreamsim.json").is_file():
            raise RuntimeError("Preserved completed metric disappeared")
    if len(audits) != 105:
        raise RuntimeError("Wrong replacement count")
    write(Path(dispatch["stage"])/"HARMONIZATION_COMPLETE.json", dict(passed=True, total=216,
        preserved=111, replaced=105, gpu=TARGET_GPU, replacements=audits,
        interpretation="Fixed GPU model removes the allocation confound; CUDA training can remain nondeterministic"))


def submit(path, public_receipt):
    dispatch, receipt = checked_dispatch(path)
    if receipt["jobs"]:
        raise RuntimeError("Existing submission; refuse duplicate jobs")
    if public_receipt.exists():
        raise RuntimeError("Preserve existing public submission receipt")
    stage = Path(dispatch["stage"])
    for name, digest in receipt["batch_script_sha256"].items():
        if sha(stage/name) != digest:
            raise RuntimeError("Batch script changed")
    logs = stage/"logs"
    logs.mkdir(exist_ok=True)
    command = ["sbatch", "--parsable", "--account=ml_at_uva", "--partition=gpu", "--constraint=a6000",
        "--gres=gpu:1", "--cpus-per-task=4", "--mem=32G", "--time=04:00:00", "--array=0-104%3",
        "--job-name=p1_a6000_harmonize", "--output="+str(logs/"train_%A_%a.out"),
        "--error="+str(logs/"train_%A_%a.err"), str(stage/"train_array.slurm")]
    job = subprocess.check_output(command, text=True).strip().split(";")[0]
    if not job.isdigit():
        raise RuntimeError("Unexpected sbatch receipt")
    receipt["jobs"]["training"] = dict(job_id=job, command=command, array="0-104%3")
    receipt["status"] = "training array submitted; budget100 first in dispatch order"
    receipt["submitted_utc"] = datetime.datetime.now(datetime.timezone.utc).isoformat()
    receipt["public_receipt"] = str(public_receipt.resolve())
    write(stage/"execution.json", receipt)
    write(public_receipt, receipt)
    command = ["sbatch", "--parsable", "--account=ml_at_uva", "--partition=standard", "--cpus-per-task=2",
        "--mem=16G", "--time=00:30:00", "--dependency=afterok:"+job, "--kill-on-invalid-dep=yes",
        "--job-name=p1_a6000_collect", "--output="+str(logs/"collect_%j.out"),
        "--error="+str(logs/"collect_%j.err"), str(stage/"collect.slurm")]
    collector = subprocess.check_output(command, text=True).strip().split(";")[0]
    if not collector.isdigit():
        raise RuntimeError("Unexpected collector sbatch receipt")
    receipt["jobs"]["collector"] = dict(job_id=collector, command=command)
    receipt["status"] = "105 hardware replacements queued; immutable 216-cell cohort collector depends on all successes"
    write(stage/"execution.json", receipt)
    write(public_receipt, receipt)
    print(json.dumps(dict(training_job_id=job, collector_job_id=collector, receipt=str(public_receipt)), indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--submit", action="store_true")
    parser.add_argument("--base-manifest", type=Path)
    parser.add_argument("--empty-manifest", type=Path)
    parser.add_argument("--stage", type=Path)
    parser.add_argument("--dispatch", type=Path)
    parser.add_argument("--public-receipt", type=Path)
    parser.add_argument("--worker-index", type=int)
    parser.add_argument("--verify-complete", action="store_true")
    args = parser.parse_args()
    if args.prepare:
        args.dispatch = prepare(args.base_manifest.resolve(), args.empty_manifest.resolve(), args.stage)
        print("PREPARED", args.dispatch)
    if args.submit:
        submit(args.dispatch, args.public_receipt)
    elif args.worker_index is not None:
        worker(args.dispatch, args.worker_index)
    elif args.verify_complete:
        verify_complete(args.dispatch)
    elif not args.prepare:
        parser.error("Choose --prepare, --submit, --worker-index, or --verify-complete")


if __name__ == "__main__":
    main()
