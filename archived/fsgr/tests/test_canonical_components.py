"""Scientific-input boundaries and fail-closed canonical launch gates."""
import copy
import importlib.util
import json
from pathlib import Path
import sys
import pytest

SCRIPTS = Path(__file__).resolve().parents[1]/"scripts"
sys.path.insert(0, str(SCRIPTS))
import run_canonical_components as runner
import submit_canonical_components as submission


def cache_fixture(tmp_path):
    pack,cache = tmp_path/"pack",tmp_path/"cache"
    pack.mkdir();cache.mkdir()
    (pack/"training.png").write_bytes(b"training pixels")
    transforms=dict(train_filenames=["training.png"],val_filenames=["validation.png"],test_filenames=["report.png"])
    runner.write(pack/"transforms.json",transforms)
    index=dict(entries=[dict(stem="training",npz="training.npz",image_h=518,image_w=518)])
    runner.write(cache/"index.json",index)
    provenance=dict(train_only=True,single_image_context=True,
        input_sha256={"training.png":runner.sha(pack/"training.png")},
        transforms_sha256=runner.sha(pack/"transforms.json"),image_size=518,
        original_layer_indices_retained=list(range(24)),cache_sha256={"index.json":runner.sha(cache/"index.json")})
    runner.write(cache/"provenance.json",provenance)
    return pack,cache


def test_teacher_membership_excludes_validation_and_reporting(tmp_path):
    pack,cache=cache_fixture(tmp_path)
    assert runner.validate_cache(pack,cache)["training_stems"]==["training"]
    data=json.loads((cache/"index.json").read_text())
    data["entries"].append(dict(stem="report",npz="report.npz",image_h=518,image_w=518))
    runner.write(cache/"index.json",data)
    with pytest.raises(RuntimeError,match="exactly the training"):
        runner.validate_cache(pack,cache)


def test_teacher_camera_hash_and_source_pixels_are_binding(tmp_path):
    pack,cache=cache_fixture(tmp_path)
    (pack/"training.png").write_bytes(b"changed pixels")
    with pytest.raises(RuntimeError,match="pixels changed"):
        runner.validate_cache(pack,cache)
    (pack/"transforms.json").write_text('{"train_filenames":["training.png"],"changed_camera":true}')
    with pytest.raises(RuntimeError,match="different camera"):
        runner.validate_cache(pack,cache)


def test_resource_abort_boundary_never_selects_a_smaller_population():
    assert runner.check_growth(4_999_999,1)==5_000_000
    assert runner.check_growth(5_000_000,0)==5_000_000
    with pytest.raises(runner.ResourceStop,match="5000001"):
        runner.check_growth(4_999_999,2)


def test_huggingface_weights_symlink_to_extensionless_blob_are_pinned(tmp_path):
    blob=tmp_path/"extensionless_blob";blob.write_bytes(b"weights")
    snapshot=tmp_path/"snapshot";snapshot.mkdir()
    (snapshot/"model.safetensors").symlink_to(blob)
    assert submission.teacher_checkpoint_hashes(snapshot)=={str(blob.resolve()):runner.sha(blob)}


def gate_fixture(tmp_path):
    cases={protocol:str(tmp_path/protocol) for protocol in ["reconstruction","heldout"]}
    tasks=[dict(protocol=protocol,arm=arm) for arm in runner.ARMS for protocol in cases]
    plan=dict(cases=cases,canary_tasks=tasks,arms=runner.ARMS)
    for task in tasks:
        directory=Path(cases[task["protocol"]])/("canary_"+task["arm"])
        audit=dict(status="passed",iterations=601,gpu="NVIDIA RTX A6000",settings=runner.ARMS[task["arm"]],
            reporting_test_scored=False,algorithmic_point_cap=False,seconds=1.,peak_allocated_bytes=100,
            final_gaussians=50001,statistics=dict(refinement_events=[dict(step=600)],peak_count=50001,
                feature_active_steps=601,teacher_rng_unchanged=True,teacher_frozen=True,
                matched_gt_audit=dict(exact_training_gt=True),feature_gradient_audit=dict(finite=True)))
        runner.write(directory/"component_audit.json",audit)
        runner.write(directory/"initial_state_audit.json",dict(shared_rng="identical",empty_adam=True))
    return plan


def test_canary_gate_rejects_a_seed_only_pair_with_different_actual_rng(tmp_path):
    plan=gate_fixture(tmp_path)
    assert submission.canary_gate(plan)["passed"]
    path=Path(plan["cases"]["heldout"])/"canary_feature/initial_state_audit.json"
    runner.write(path,dict(shared_rng="different",empty_adam=True))
    with pytest.raises(RuntimeError,match="initial optimizer/sampler/RNG"):
        submission.canary_gate(plan)


def test_canary_gate_rejects_silent_feature_disable_and_nonfinite_gradient(tmp_path):
    plan=gate_fixture(tmp_path)
    path=Path(plan["cases"]["reconstruction"])/"canary_full/component_audit.json"
    audit=json.loads(path.read_text());audit["statistics"]["feature_active_steps"]=0
    runner.write(path,audit)
    with pytest.raises(RuntimeError,match="perceptual path"):
        submission.canary_gate(plan)
    audit["statistics"]["feature_active_steps"]=601
    audit["statistics"]["feature_gradient_audit"]["finite"]=False
    runner.write(path,audit)
    with pytest.raises(RuntimeError,match="perceptual path"):
        submission.canary_gate(plan)


def test_failed_canary_gate_never_submits_cheap_full_jobs(tmp_path,monkeypatch):
    plan=dict(stage=str(tmp_path));receipt=dict(jobs={})
    monkeypatch.setattr(submission,"checked_plan",lambda path:(plan,receipt))
    def fail(plan):raise RuntimeError("failed feature canary")
    monkeypatch.setattr(submission,"canary_gate",fail)
    calls=[];monkeypatch.setattr(submission,"sbatch",lambda *args,**kwargs:calls.append(args))
    with pytest.raises(RuntimeError,match="failed feature"):
        submission.verify(tmp_path/"PLAN.json",release=True)
    assert calls==[]
    assert not json.loads((tmp_path/"CANARIES_FAILED.json").read_text())["cheap_full_released"]


def test_successful_gate_releases_eight_jobs_and_defers_feature_full(tmp_path,monkeypatch):
    plan=dict(stage=str(tmp_path));receipt=dict(jobs={})
    monkeypatch.setattr(submission,"checked_plan",lambda path:(plan,receipt))
    monkeypatch.setattr(submission,"canary_gate",lambda plan:dict(passed=True))
    calls=[]
    def sbatch(*args,**kwargs):
        calls.append((args,kwargs));return dict(job_id=str(len(calls)))
    monkeypatch.setattr(submission,"sbatch",sbatch)
    submission.verify(tmp_path/"PLAN.json",release=True)
    assert calls[0][0][1]=="cheap_full" and calls[0][0][4]=="0-7%2"
    assert calls[1][1]["dependency"]=="afterany:1"
    assert set(receipt["jobs"])=={"cheap_full","collect_cheap"}


def test_partial_cheap_collector_retains_resource_failures_and_missing_tasks(tmp_path,monkeypatch):
    case=tmp_path/"case"
    runner.write(case/"native/RESOURCE_FAILURE.json",dict(status="resource_failure",last_saved_artifact="step500.ckpt"))
    plan=dict(stage=str(tmp_path),cases=dict(reconstruction=str(case)),cheap_full_tasks=[
        dict(protocol="reconstruction",arm="native"),dict(protocol="reconstruction",arm="disabled")])
    monkeypatch.setattr(submission,"checked_plan",lambda path:(plan,{}))
    submission.collect(tmp_path/"PLAN.json")
    result=json.loads((tmp_path/"CHEAP_FULL_RESULTS.json").read_text())
    assert result["status"]=="partial_with_failures_preserved"
    assert [row["status"] for row in result["rows"]]==["resource_failure","missing_or_interrupted"]
