"""Finite evidence cycle: combination -> stability check -> fresh-base replication.

Run from a pinned controller snapshot after a collection job. This never scores
reporting-test images or changes gates. At most two follow-up cohorts are
created. Missing/invalid results stop advancement and remain execution issues.
"""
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


def decide(result, phase):
    if result.get("status") != "complete_discovery_only" or not all(
        all(checks.values()) for checks in result.get("integrity", {}).values()
    ) or not result.get("integrity"):
        return dict(action="stop_execution_issue", reason="Incomplete or failed matched-control audit")
    options = [name for name in result["arms"] if name != "stock"]
    eligible = [name for name in options if result["comparisons"][name].get(
        "combination_qualified", result["comparisons"][name]["advance_to_replication"])]
    score = lambda name: result["arms"][name]["aggregate"]["dreamsim"]
    if phase == "replication":
        return dict(action="cycle_complete", qualified=eligible,
                    reason="Fresh-base replication recorded; additional captures and held-out evidence still required")
    if eligible:
        return dict(action="replicate", candidate=min(eligible, key=score),
                    reason="Fixed mean/per-view gates passed; test the same settings on a fresh base training seed")
    if phase == "combo":
        return dict(action="stability", candidate=min(options, key=score),
                    reason="No learned option passed; test one predeclared0.1 LR factor against a matched native control")
    return dict(action="cycle_complete", qualified=[],
                reason="Neither the initial losses/combination nor the smaller-update screen qualified; retain negative evidence")


def submit_jobs(run, controller, phase):
    spec = json.loads((run / "spec.json").read_text())
    status_file = run / "submission.json"
    status = json.loads(status_file.read_text()) if status_file.exists() else dict(jobs={}, attempts=[])
    (run / "logs").mkdir(exist_ok=True)

    def submit(key, args):
        if key in status["jobs"]:
            return status["jobs"][key]
        resources = ["--partition=standard", "--cpus-per-task=2", "--mem=8G"] if key in ("report", "advance") else [
            "--partition=gpu", "--gres=gpu:1", "--constraint=a6000|a40", "--cpus-per-task=4", "--mem=64G"]
        command = ["sbatch", "--parsable", "--account=ml_at_uva"] + resources + [
            f"--output={run}/logs/%x_%A_%a.out", f"--error={run}/logs/%x_%A_%a.err"] + args
        try:
            response = subprocess.run(command, text=True, capture_output=True, timeout=45)
        except subprocess.TimeoutExpired:
            status["attempts"].append(dict(key=key, command=command, error="submission timeout; inspect Slurm before any retry"))
            write(status_file, status)
            raise
        status["attempts"].append(dict(key=key, command=command, stdout=response.stdout,
                                       stderr=response.stderr, returncode=response.returncode))
        write(status_file, status)
        if response.returncode:
            raise RuntimeError(response.stderr)
        job = response.stdout.strip().split(";")[0]
        if not job.isdigit():
            raise RuntimeError("Unexpected Slurm ID")
        status["jobs"][key] = job
        write(status_file, status)
        return job

    canary = submit("canary", ["--time=00:30:00", "--job-name=fsgr_cycle_canary", str(run / "source/scripts/canary.sh")])
    pilot = submit("pilot", ["--time=01:00:00", "--job-name=fsgr_cycle_pilot", f'--array=0-{len(spec["arms"])-1}%1',
                              "--dependency=afterok:" + canary, "--kill-on-invalid-dep=yes", str(run / "source/scripts/pilot.sh")])
    report = submit("report", ["--time=00:05:00", "--job-name=fsgr_cycle_report", "--dependency=afterany:" + pilot,
                 "--wrap=" + shlex.join(["/home/qzf7nj/.conda/envs/ns2/bin/python", str(run / "source/scripts/collect_evidence_revision.py"), str(run)])])
    submit("advance", ["--time=00:10:00", "--job-name=fsgr_cycle_advance", "--dependency=afterany:" + report,
             "--wrap=" + shlex.join(["/home/qzf7nj/.conda/envs/ns2/bin/python", str(controller / "source/scripts/advance_evidence_revision.py"),
                                     "--controller-dir", str(controller), "--parent-run", str(run), "--phase", phase])])
    return status


def prepare_child(controller, parent, decision, parent_phase):
    parent_spec = json.loads((parent / "spec.json").read_text())
    kind = decision["action"]
    child = controller / ("stability_lr01" if kind == "stability" else "fresh_base_seed43")
    if (child / "spec.json").exists():
        return child
    if child.exists():
        raise RuntimeError("Inspect partial child snapshot before retrying")
    child.mkdir()
    source = child / "source"
    shutil.copytree(controller / "source", source, ignore=shutil.ignore_patterns("__pycache__"))
    spec = dict(parent_spec)
    spec.update(run_dir=str(child), arms=["stock", decision["candidate"]], submitted_arms=["stock", decision["candidate"]],
                reference_arms={}, reference_artifact_sha256={}, parent_run=str(parent),
                created_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
                followup_reason=decision["reason"], phase="stability" if kind == "stability" else "replication")
    if kind == "stability":
        spec["learning_rate_factor"] = .1
    else:
        import yaml
        completion = Path(json.loads((controller / "controller.json").read_text())["fresh_base_completion"])
        config_path = Path(json.loads(completion.read_text())["config"])
        config = yaml.load(config_path.read_text(), Loader=yaml.Loader)
        if config.machine.seed != 43:
            raise RuntimeError("Fresh base does not have training seed43")
        checkpoint = config_path.parent / "nerfstudio_models/step-000029999.ckpt"
        spec.update(config=str(config_path), checkpoint=str(checkpoint),
                    pack=str(config.pipeline.datamanager.dataparser.data.resolve()), base_training_seed=43,
                    base_config_sha256=hashlib.sha256(config_path.read_bytes()).hexdigest(),
                    checkpoint_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest())
    template = (source / "scripts/pilot.sh").read_text().split("arms=(", 1)[0]
    header = "\n".join(line for line in template.splitlines() if not line.startswith("export PYTHONPATH=")) + "\n"
    header += "export PYTHONPATH=" + shlex.quote(str(source / "python")) + "\n"
    command = ["/home/qzf7nj/.conda/envs/ns2/bin/python", "-u", str(source / "scripts/evidence_revision_pilot.py"), "--run-dir", str(child)]
    (source / "scripts/canary.sh").write_text(header + "\n".join(
        shlex.join(command + ["--arm", arm, "--steps", "3", "--canary"]) for arm in spec["arms"]) + "\n")
    shell = header + 'arms=(' + ' '.join(spec["arms"]) + ')\narm="${arms[${SLURM_ARRAY_TASK_ID}]}"\n'
    shell += shlex.join(command) + ' --arm "${arm}" --steps 300\n'
    for label in ("base_validation", "final_validation"):
        shell += shlex.join(["/scratch/qzf7nj/conda/envs/fsgr_dreamsim_recovery/bin/python",
                             str(source / "scripts/paper1_v2_dreamsim.py"), "--evaluation"]) + " " + shlex.quote(str(child)) + '/"${arm}"/' + label + "\n"
    (source / "scripts/pilot.sh").write_text(shell)
    spec["source_sha256"] = {str(p.relative_to(source)):hashlib.sha256(p.read_bytes()).hexdigest() for p in source.rglob("*") if p.is_file()}
    write(child / "spec.json", spec)
    (child / "STATUS.md").write_text("# Follow-up discovery experiment\n\n" + decision["reason"] + "\n\nValidation scoring only; original reconstruction train/reporting overlap remains. Two arms share the same base, camera order and Adam history. No positive method claim.\n")
    return child


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--controller-dir", type=Path, required=True)
    p.add_argument("--parent-run", type=Path, required=True)
    p.add_argument("--phase", choices=["combo", "stability", "replication"], required=True)
    args = p.parse_args()
    controller, parent = args.controller_dir.resolve(), args.parent_run.resolve()
    pin = json.loads((controller / "controller.json").read_text())
    for name, digest in pin["source_sha256"].items():
        if hashlib.sha256((controller / "source" / name).read_bytes()).hexdigest() != digest:
            raise RuntimeError("Controller snapshot changed: " + name)
    result_path = parent / "RESULTS.json"
    result = json.loads(result_path.read_text()) if result_path.exists() else {}
    decision = decide(result, args.phase)
    decision.update(time_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(), parent=str(parent), phase=args.phase)
    if decision["action"] in ("stability", "replicate"):
        child = prepare_child(controller, parent, decision, args.phase)
        decision["child"] = str(child)
        write(controller / (args.phase + "_decision.json"), decision)
        status = submit_jobs(child, controller, "stability" if decision["action"] == "stability" else "replication")
        decision["jobs"] = status["jobs"]
    write(controller / (args.phase + "_decision.json"), decision)
    write(controller / "CURRENT_DECISION.json", decision)
    print(json.dumps(decision, indent=2))


if __name__ == "__main__":
    main()
