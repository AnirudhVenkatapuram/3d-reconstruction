"""Submit only the failed work; preserve completed models and old attempts."""
import json
from pathlib import Path
import subprocess
import sys

RUN = Path(__file__).resolve().parent
status_path = RUN / "submission.json"
status = json.loads(status_path.read_text()) if status_path.exists() else {"jobs": {}, "attempts": []}


def submit(key, args):
    if key in status["jobs"]:
        return status["jobs"][key]
    command = ["sbatch", "--parsable", "--account=ml_at_uva",
        "--output=" + str(RUN / "logs/%x_%j.out"), "--error=" + str(RUN / "logs/%x_%j.err")] + args
    response = subprocess.run(command, check=True, text=True, capture_output=True)
    job = response.stdout.strip().split(";")[0]
    assert job.isdigit()
    status["jobs"][key] = job
    status["attempts"].append({"key": key, "command": command, "stdout": response.stdout})
    tmp = status_path.with_suffix(".tmp")
    tmp.write_text(json.dumps(status, indent=2) + "\n")
    tmp.replace(status_path)
    print(key, job, flush=True)
    return job


score = submit("score_completed", ["--partition=gpu", "--constraint=a6000", "--gres=gpu:1",
    "--cpus-per-task=4", "--mem=32G", "--time=01:00:00", "--job-name=fsgr_recover_scores",
    "--wrap=" + sys.executable + " " + str(RUN / "score_completed.py")])
shell = str(RUN / "source/scripts/sbatch_fsgr_corrected.slurm")


def stage(stage_name, variant="", dependency=None):
    args = ["--partition=gpu", "--constraint=a100_80gb", "--job-name=fsgr_recover_" + (variant or stage_name),
        f"--export=ALL,FSGR_RUN_DIR={RUN},FSGR_STAGE={stage_name},FSGR_VARIANT={variant},FSGR_CUDA_ARCH_LIST=8.0"]
    if stage_name == "preflight":
        args += ["--time=01:00:00", "--mem=32G"]
    if stage_name == "evaluate":
        args += ["--time=04:00:00"]
    if dependency:
        args += ["--dependency=afterok:" + dependency, "--kill-on-invalid-dep=yes"]
    return submit(stage_name + (":" + variant if variant else ""), args + [shell])


preflight = stage("preflight")
evaluations = []
for variant in ["A3_perceptual", "A4_full"]:
    training = stage("train", variant, preflight)
    evaluations.append(stage("evaluate", variant, training))
submit("summary", ["--partition=standard", "--cpus-per-task=1", "--mem=2G", "--time=00:10:00",
    "--job-name=fsgr_recovery_summary", "--dependency=afterany:" + ":".join([score] + evaluations),
    "--wrap=" + sys.executable + " " + str(RUN / "collect_results.py")])
