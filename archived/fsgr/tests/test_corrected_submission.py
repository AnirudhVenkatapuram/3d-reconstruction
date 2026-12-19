"""Validate Slurm account/dependency wiring without contacting a controller."""
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys


SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


def test_corrected_submission_uses_account_and_dependency_gates(tmp_path):
    spec = importlib.util.spec_from_file_location("corrected_submit", SCRIPTS / "submit_fsgr_corrected.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    run = tmp_path / "run"
    source = run / "source/scripts"
    source.mkdir(parents=True)
    (source / "sbatch_fsgr_corrected.slurm").write_text("#!/bin/bash\n")
    manifest = {"run_dir": str(run), "account": "ml_at_uva", "max_iterations": 30000,
                "source_sha256": {}, "variants": module.VARIANTS}
    (run / "manifest.json").write_text(json.dumps(manifest))
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    capture = tmp_path / "commands.jsonl"
    fake = bin_dir / "sbatch"
    fake.write_text(f"#!{sys.executable}\n" +
        "import json, os, pathlib, sys\n" +
        "p=pathlib.Path(os.environ['SBATCH_CAPTURE'])\n" +
        "n=len(p.read_text().splitlines()) if p.exists() else 0\n" +
        "with p.open('a') as f: f.write(json.dumps(sys.argv[1:])+'\\n')\n" +
        "print(1000+n)\n")
    fake.chmod(0o755)
    env = {**os.environ, "PATH": str(bin_dir) + os.pathsep + os.environ["PATH"], "SBATCH_CAPTURE": str(capture)}
    cmd = [sys.executable, str(SCRIPTS / "submit_fsgr_corrected.py"), "--run-dir", str(run)]
    subprocess.run(cmd, env=env, check=True, capture_output=True, text=True)
    commands = [json.loads(line) for line in capture.read_text().splitlines()]
    assert len(commands) == 13
    for command in commands:
        assert command[command.index("--account")+1] == "ml_at_uva"
    for i in range(1, len(commands), 2):
        assert commands[i][commands[i].index("--dependency")+1] == "afterok:1000"
        assert commands[i+1][commands[i+1].index("--dependency")+1] == f"afterok:{1000+i}"
    subprocess.run(cmd, env=env, check=True, capture_output=True, text=True)
    assert len(capture.read_text().splitlines()) == 13


def test_failed_submission_records_error_and_stops(tmp_path):
    run = tmp_path / "run"
    run.mkdir()
    (run / "manifest.json").write_text(json.dumps({"run_dir": str(run), "account": "ml_at_uva",
        "max_iterations": 30000, "source_sha256": {}, "variants": {}}))
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    fake = bin_dir / "sbatch"
    fake.write_text("#!/bin/bash\necho 'controller unavailable' >&2\nexit 1\n")
    fake.chmod(0o755)
    env = {**os.environ, "PATH": str(bin_dir) + os.pathsep + os.environ["PATH"]}
    result = subprocess.run([sys.executable, str(SCRIPTS / "submit_fsgr_corrected.py"),
                             "--run-dir", str(run)], env=env, capture_output=True, text=True)
    assert result.returncode == 1
    status = json.loads((run / "submission.json").read_text())
    assert not status["jobs"]
    assert "controller unavailable" in status["attempts"][0]["stderr"]
