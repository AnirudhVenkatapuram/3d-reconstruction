"""Freeze original-component601-step canaries; release only eight cheap full runs.

No quality-based stop/selection. Feature-only/Full30k scripts are prepared but are
never submitted automatically. All generated experiment artifacts live on scratch.
"""
from pathlib import Path
import argparse
import copy
import datetime
import hashlib
import json
import os
import shlex
import shutil
import subprocess
import sys
import zipfile

from run_canonical_components import ARMS, CHEAP, CEILING, sha, validate_cache, write

PYTHON = "/home/qzf7nj/.conda/envs/ns2/bin/python"
TAG = "20261028_wriva_original_components_v2"


def read(path):
    return json.loads(Path(path).read_text())


def teacher_checkpoint_hashes(checkpoint):
    # HF snapshot logical names have suffixes; resolved blob names usually do not.
    files=[path for path in Path(checkpoint).rglob("*") if path.is_file()]
    if not any(path.suffix in [".safetensors", ".bin", ".pt"] for path in files):
        raise RuntimeError("No pinned teacher weights found")
    return {str(path.resolve()):sha(path) for path in files}


def prepare(repo, stage):
    if stage.exists():
        raise RuntimeError("Preserve existing component cohort")
    research = repo.parents[1]/"local_artifacts/fsgr_research"
    inputs = {}
    for protocol in ["reconstruction", "heldout"]:
        parent = research/f"20261027_wriva_saliency_{protocol}_v1"
        prior = read(parent/"spec.json")
        cache_audit = validate_cache(prior["pack"], prior["feature_cache_dir"])
        cache = Path(prior["feature_cache_dir"])
        for entry in read(cache/"index.json")["entries"]:
            with zipfile.ZipFile(cache/entry["npz"]) as archive:
                if not {"tokens.npy", "saliency.npy"} <= set(archive.namelist()):
                    raise RuntimeError("Original-component cache lacks tokens or saliency")
        reference = Path(prior["config"]).parents[4]/"initialization.json"
        if read(reference)["seed"] != 42:
            raise RuntimeError("Expected canonical training seed42")
        inputs[protocol] = dict(parent=parent, prior=prior, reference=reference, cache_audit=cache_audit)
    if inputs["reconstruction"]["prior"]["vggt_checkpoint"] != inputs["heldout"]["prior"]["vggt_checkpoint"]:
        raise RuntimeError("Teacher checkpoint differs across protocols")
    stage.mkdir(parents=True)
    stage = stage.resolve()
    source = stage/"source"
    (source/"scripts").mkdir(parents=True)
    shutil.copytree(repo/"fsgr/fsgr", source/"python/fsgr", ignore=shutil.ignore_patterns("__pycache__"))
    shutil.copytree(inputs["reconstruction"]["parent"]/"source/python/vggt", source/"python/vggt",
                    ignore=shutil.ignore_patterns("__pycache__"))
    for protocol, item in inputs.items():
        provenance = read(Path(item["prior"]["feature_cache_dir"])/"provenance.json")
        for name,digest in provenance["source_sha256"].items():
            if name.startswith("python/vggt/") and sha(source/name) != digest:
                raise RuntimeError("Frozen VGGT implementation differs from teacher cache")
    scripts = repo/"fsgr/scripts"
    for name in ["run_canonical_components.py", "submit_canonical_components.py", "validate_depth_control.py"]:
        shutil.copy2(scripts/name, source/"scripts"/name)
    native_snapshot = read(repo/"papers/paper1/experiment_manifest_v2_effective_20261027.json")["source_snapshot"]
    for name in ["paper1_v2_run.py", "paper1_v2_dreamsim.py"]:
        original = Path(native_snapshot["path"])/name
        if sha(original) != native_snapshot["sha256"][name]:
            raise RuntimeError("Original native runtime changed")
        shutil.copy2(original, source/"scripts"/name)
    frozen = {str(path.relative_to(source)):sha(path) for path in source.rglob("*") if path.is_file()}
    checkpoint = Path(inputs["reconstruction"]["prior"]["vggt_checkpoint"])
    teacher_hashes = teacher_checkpoint_hashes(checkpoint)
    cases = {}
    for protocol,item in inputs.items():
        prior = item["prior"]
        case = stage/"cases"/protocol
        case.mkdir(parents=True)
        (case/"source").symlink_to(source, target_is_directory=True)
        prior_environment = read(item["reference"].parent/"environment.json")
        native_hashes = {row["path"]:row["sha256"] for row in prior_environment["sources"].values()}
        pinned = dict(teacher_hashes, **native_hashes)
        pinned[str(item["reference"])] = sha(item["reference"])
        pinned[str(Path(prior["pack"])/"transforms.json")] = sha(Path(prior["pack"])/"transforms.json")
        pinned[str(Path(prior["feature_cache_dir"])/"provenance.json")] = sha(Path(prior["feature_cache_dir"])/"provenance.json")
        spec = dict(tag=TAG, capture="t02", protocol=protocol, training_seed=42,
            pack=prior["pack"], feature_cache_dir=prior["feature_cache_dir"],
            vggt_checkpoint=prior["vggt_checkpoint"], reference_initialization=str(item["reference"]),
            arms=ARMS, canary_steps=601, full_steps=30000, resource_stop_gaussians=CEILING,
            algorithmic_point_cap=False, resource_rule="Abort if final population after duplicate/two-child split would exceed5M; temporary N+2selected split allocation is not bounded; never truncate candidates or prune/resume",
            checkpoint_every=dict(canary=100,full=1000), cache_audit=item["cache_audit"], source_sha256=frozen,
            input_sha256=pinned, reporting_test_scored=False, validation_only=True,
            default_feature="activation/matched_gt,lastlayer,518,every1,checkpointing,beta.1,uncapped gradient",
            student="identical native50kinit,black background,WRIVA fixed supplied cameras,canonical30k native ADC/Adam",
            heldout_teacher_excludes_validation_reporting=True)
        write(case/"spec.json", spec)
        cases[protocol] = str(case)
    plan = dict(tag=TAG, account="ml_at_uva", gpu="NVIDIA RTX A6000", constraint="a6000",
        stage=str(stage), cases=cases, arms=ARMS, canary_steps=601, full_steps=30000,
        canary_tasks=[dict(protocol=protocol, arm=arm) for arm in ARMS for protocol in cases],
        cheap_full_tasks=[dict(protocol=protocol, arm=arm) for arm in CHEAP for protocol in cases],
        deferred_feature_full_tasks=[dict(protocol=protocol, arm=arm) for arm in ["feature", "full"] for protocol in cases],
        source_sha256=frozen, case_spec_sha256={name:sha(Path(path)/"spec.json") for name,path in cases.items()},
        resource_stop_gaussians=CEILING, selection_uses_validation_metrics=False,
        default_feature_full_submission="Deferred until measured canary resource/cost review; not automatically submitted",
        gate="All12canaries pass finite/native/init/teacher/cache/RNG/ADC checks before eight cheap30k trainings",
        confirmation_scope="Discovery t02seed42; no method benefit or robustness claim")
    write(stage/"PLAN.json", plan)
    shell = "#!/bin/bash\nset -euo pipefail\nmodule load gcc/11.4.0\nmodule load cuda/12.8.0\n"
    shell += "export PATH=/home/qzf7nj/.conda/envs/ns2/bin:\"${PATH}\"\nexport PYTHONNOUSERSITE=1\n"
    shell += "export PYTHONDONTWRITEBYTECODE=1\nexport OMP_NUM_THREADS=4\nexport MKL_NUM_THREADS=4\n"
    shell += "export TORCH_CUDA_ARCH_LIST='8.0;8.6'\nexport MAX_JOBS=4\nexport HF_HUB_OFFLINE=1\n"
    shell += "export TORCH_EXTENSIONS_DIR=/scratch/qzf7nj/wriva/paper1_v2/torch_extensions_cuda128\n"
    shell += "export PYTHONPATH="+shlex.quote(str(source/"python"))+"\n"
    command = [PYTHON, str(source/"scripts/submit_canonical_components.py"), "--plan", str(stage/"PLAN.json"), "--phase"]
    for phase in ["canary", "cheap_full", "deferred_feature_full"]:
        text = shell+shlex.join(command+[phase, "--task"])+ ' "$SLURM_ARRAY_TASK_ID"\n'
        (stage/(phase+".sh")).write_text(text)
    controller = "#!/bin/bash\nset -euo pipefail\nexport PYTHONNOUSERSITE=1\nexport PYTHONDONTWRITEBYTECODE=1\n"
    (stage/"release_cheap.sh").write_text(controller+shlex.join(command+["verify", "--release-cheap"])+"\n")
    (stage/"collect_cheap.sh").write_text(controller+shlex.join(command+["collect"])+"\n")
    receipt = dict(tag=TAG, account="ml_at_uva", stage=str(stage), plan_sha256=sha(stage/"PLAN.json"),
        status="prepared", jobs={}, batch_sha256={path.name:sha(path) for path in stage.glob("*.sh")},
        deferred_feature_full_script=str(stage/"deferred_feature_full.sh"), feature_full_submitted=False)
    write(stage/"execution.json", receipt)
    alias = research/TAG
    if alias.exists() or alias.is_symlink():
        raise RuntimeError("Preserve existing artifact alias")
    alias.symlink_to(stage, target_is_directory=True)
    return stage/"PLAN.json"


def checked_plan(path):
    plan = read(path)
    stage = Path(plan["stage"])
    receipt = read(stage/"execution.json")
    if sha(path) != receipt["plan_sha256"]:
        raise RuntimeError("Frozen component plan changed")
    for protocol,case in plan["cases"].items():
        if sha(Path(case)/"spec.json") != plan["case_spec_sha256"][protocol]:
            raise RuntimeError("Frozen case settings changed")
    for name,digest in plan["source_sha256"].items():
        if sha(stage/"source"/name) != digest:
            raise RuntimeError("Frozen component source changed: "+name)
    for name,digest in receipt["batch_sha256"].items():
        if sha(stage/name) != digest:
            raise RuntimeError("Frozen component batch script changed")
    return plan, receipt


def canary_gate(plan):
    rows, initial = [], {}
    for task in plan["canary_tasks"]:
        directory = Path(plan["cases"][task["protocol"]])/("canary_"+task["arm"])
        audit = read(directory/"component_audit.json")
        if audit["status"] != "passed" or audit["iterations"] != 601 or audit["gpu"] != "NVIDIA RTX A6000":
            raise RuntimeError("Canonical canary failed to execute the frozen design")
        if audit["settings"] != plan["arms"][task["arm"]] or audit["reporting_test_scored"]:
            raise RuntimeError("Canonical canary changed objectives or evaluated reporting views")
        stats = audit["statistics"]
        if not any(row["step"] == 600 for row in stats["refinement_events"]):
            raise RuntimeError("Canary did not exercise native ADC at600")
        if stats["peak_count"] > CEILING or audit["algorithmic_point_cap"]:
            raise RuntimeError("Canary resource policy differs")
        state = read(directory/"initial_state_audit.json")
        if task["protocol"] in initial and initial[task["protocol"]] != state:
            raise RuntimeError("Canary initial optimizer/sampler/RNG/native settings differ: "+task["arm"])
        initial[task["protocol"]] = state
        if task["arm"] in ["feature", "full"]:
            if (stats["feature_active_steps"] != 601 or not stats["teacher_rng_unchanged"] or
                not stats["teacher_frozen"] or not stats["matched_gt_audit"]["exact_training_gt"] or
                not stats["feature_gradient_audit"]["finite"]):
                raise RuntimeError("Active perceptual path was not verified")
        rows.append(dict(task=task, audit_sha256=sha(directory/"component_audit.json"),
            seconds=audit["seconds"], peak_allocated_bytes=audit["peak_allocated_bytes"],
            final_gaussians=audit["final_gaussians"],
            feature_gradient_audit=stats["feature_gradient_audit"]))
    return dict(passed=True, canaries=rows, initial_states_identical_within_protocol=True,
                no_quality_based_selection=True, reporting_test_scored=False)


def sbatch(stage, name, script, gpu=False, array=None, dependency=None):
    logs=stage/"logs"
    logs.mkdir(exist_ok=True)
    command=["sbatch", "--parsable", "--account=ml_at_uva", "--partition="+("gpu" if gpu else "standard"),
        "--cpus-per-task="+("4" if gpu else "2"), "--mem="+("32G" if gpu else "16G"),
        "--time="+("00:40:00" if name=="canary" else ("02:00:00" if gpu else "00:20:00")),
        "--job-name=fsgr_components_"+name, "--output="+str(logs/(name+"_%A_%a.out")),
        "--error="+str(logs/(name+"_%A_%a.err"))]
    if gpu:
        command += ["--constraint=a6000", "--gres=gpu:1"]
    if array:
        command += ["--array="+array]
    if dependency:
        command += ["--dependency="+dependency, "--kill-on-invalid-dep=yes"]
    command += [str(script)]
    job=subprocess.check_output(command,text=True).strip().split(";")[0]
    if not job.isdigit():
        raise RuntimeError("Unexpected Slurm receipt")
    return dict(job_id=job, command=command)


def submit(path):
    plan,receipt=checked_plan(path)
    if receipt["jobs"]:
        raise RuntimeError("Preserve existing component submission")
    stage=Path(plan["stage"])
    receipt["jobs"]["canary"]=sbatch(stage,"canary",stage/"canary.sh",True,"0-11%2")
    receipt["status"]="12 canonical601step canaries submitted; no full feature training released"
    receipt["submitted_utc"]=datetime.datetime.now(datetime.timezone.utc).isoformat()
    write(stage/"execution.json",receipt)
    receipt["jobs"]["release_cheap"]=sbatch(stage,"release_cheap",stage/"release_cheap.sh",
        dependency="afterany:"+receipt["jobs"]["canary"]["job_id"])
    write(stage/"execution.json",receipt)
    print(json.dumps(receipt["jobs"],indent=2))


def verify(path, release=False):
    plan,receipt=checked_plan(path)
    stage=Path(plan["stage"])
    try:
        result=canary_gate(plan)
    except Exception as error:
        write(stage/"CANARIES_FAILED.json",dict(passed=False,error=repr(error),cheap_full_released=False))
        raise
    write(stage/"CANARIES_PASSED.json",result)
    if release:
        if "cheap_full" in receipt["jobs"]:
            raise RuntimeError("Cheap full cohort was already submitted")
        receipt["jobs"]["cheap_full"]=sbatch(stage,"cheap_full",stage/"cheap_full.sh",True,"0-7%2")
        receipt["status"]="All12canaries passed; eight cheap full runs submitted; feature/Full30k remain deferred"
        write(stage/"execution.json",receipt)
        receipt["jobs"]["collect_cheap"]=sbatch(stage,"collect_cheap",stage/"collect_cheap.sh",
            dependency="afterany:"+receipt["jobs"]["cheap_full"]["job_id"])
        write(stage/"execution.json",receipt)
        print(json.dumps(receipt["jobs"],indent=2))


def worker(path,phase,index):
    plan,_=checked_plan(path)
    tasks=plan[{"canary":"canary_tasks", "cheap_full":"cheap_full_tasks", "deferred_feature_full":"deferred_feature_full_tasks"}[phase]]
    task=tasks[index]
    if phase!="canary" and not read(Path(plan["stage"])/"CANARIES_PASSED.json")["passed"]:
        raise RuntimeError("No matched successful canary cohort")
    case=Path(plan["cases"][task["protocol"]])
    scripts=Path(plan["stage"])/"source/scripts"
    command=[PYTHON,str(scripts/"run_canonical_components.py"),"--run-dir",str(case),"--arm",task["arm"]]
    if phase=="canary":command += ["--canary"]
    subprocess.run(command,check=True)
    if phase!="canary":
        subprocess.run([PYTHON,str(scripts/"validate_depth_control.py"),str(case),task["arm"]],check=True)
        subprocess.run(["/scratch/qzf7nj/conda/envs/fsgr_dreamsim_recovery/bin/python",
            str(scripts/"paper1_v2_dreamsim.py"),"--evaluation",str(case/task["arm"]/"validation")],check=True)


def collect(path):
    plan,_=checked_plan(path)
    rows=[]
    for task in plan["cheap_full_tasks"]:
        directory=Path(plan["cases"][task["protocol"]])/task["arm"]
        failures={name:read(directory/name) for name in ["RESOURCE_FAILURE.json","EXECUTION_FAILURE.json"]
                  if (directory/name).exists()}
        if failures:
            rows.append(dict(task=task,status="resource_failure" if "RESOURCE_FAILURE.json" in failures else "execution_failure",
                failures=failures));continue
        if not (directory/"component_audit.json").exists():
            rows.append(dict(task=task,status="missing_or_interrupted"));continue
        audit=read(directory/"component_audit.json")
        metric=directory/"validation/metrics_dreamsim.json"
        if not metric.exists():
            rows.append(dict(task=task,status="validation_missing_or_failed",audit_sha256=sha(directory/"component_audit.json")));continue
        data=read(metric)
        if audit["iterations"]!=30000 or audit["status"]!="passed" or audit["reporting_test_scored"]:
            raise RuntimeError("Incomplete canonical cheap full run")
        rows.append(dict(task=task,status="complete",audit_sha256=sha(directory/"component_audit.json"),
            validation_metric_sha256=sha(metric),aggregate=data["aggregate"],
            final_gaussians=audit["final_gaussians"],seconds=audit["seconds"]))
    status="complete_cheap_discovery_only" if all(row["status"]=="complete" for row in rows) else "partial_with_failures_preserved"
    write(Path(plan["stage"])/"CHEAP_FULL_RESULTS.json",dict(status=status,
        rows=rows,feature_full_30k_complete=False,reporting_test_scored=False,positive_method_claim=False))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepare",action="store_true")
    parser.add_argument("--submit",action="store_true")
    parser.add_argument("--repo",type=Path,default=Path(__file__).resolve().parents[2])
    parser.add_argument("--stage",type=Path,default=Path("/scratch/qzf7nj/wriva/fsgr_research")/TAG)
    parser.add_argument("--plan",type=Path)
    parser.add_argument("--phase",choices=["canary","cheap_full","deferred_feature_full","verify","collect"])
    parser.add_argument("--task",type=int)
    parser.add_argument("--release-cheap",action="store_true")
    args=parser.parse_args()
    if args.prepare:
        new_stage=not args.stage.exists()
        try:args.plan=prepare(args.repo.resolve(),args.stage)
        except BaseException as error:
            if new_stage and args.stage.exists():
                write(args.stage/"PREPARATION_FAILURE.json",dict(status="preparation_failure",error=repr(error),jobs_submitted=False))
            raise
    if args.submit:submit(args.plan)
    elif args.phase=="verify":verify(args.plan,args.release_cheap)
    elif args.phase=="collect":collect(args.plan)
    elif args.task is not None:worker(args.plan,args.phase,args.task)
