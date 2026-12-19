import importlib.util
from pathlib import Path

import pytest


path = Path(__file__).resolve().parents[1] / "scripts/collect_evidence_revision.py"
spec = importlib.util.spec_from_file_location("evidence_screen", path)
screen = importlib.util.module_from_spec(spec)
spec.loader.exec_module(screen)
advance_path = path.with_name("advance_evidence_revision.py")
advance_spec = importlib.util.spec_from_file_location("evidence_advance", advance_path)
advance = importlib.util.module_from_spec(advance_spec)
advance_spec.loader.exec_module(advance)


def scores(values):
    return dict(aggregate=dict(dreamsim=sum(values.values()) / len(values)),
                per_image=[dict(image_stem=k, dreamsim=v) for k,v in values.items()])


def test_mean_gain_does_not_hide_large_per_view_regression():
    reference = scores(dict(a=.02, b=.2, c=.2, d=.2, e=.2))
    candidate = scores(dict(a=.03, b=.1, c=.1, d=.1, e=.1))
    result = screen.assess(reference, candidate)
    assert result["mean_improved"] and result["fraction_not_worse"] == .8
    assert result["large_regressions"] == [dict(image="a", change=.03-.02)]
    assert not result["pass_gate"]


def test_pending_control_outputs_are_pinned_after_completion(tmp_path):
    import json
    import hashlib
    reference = tmp_path / "control_output.json"
    reference.write_text('{"finished": true}')
    run = tmp_path / "run"
    run.mkdir()
    (run / "spec.json").write_text(json.dumps(dict(arms=["stock"],
        reference_pending_artifacts=[str(reference)])))
    assert screen.collect(run)["status"] == "incomplete"
    pinned = json.loads((run / "REFERENCE_OUTPUT_SHA256.json").read_text())
    assert pinned[str(reference)] == hashlib.sha256(reference.read_bytes()).hexdigest()
    reference.write_text('{"finished": false}')
    with pytest.raises(RuntimeError, match="finalized reference output changed"):
        screen.collect(run)


def test_comparison_uses_image_identity_and_rejects_changed_views():
    reference = scores(dict(a=.1, b=.2))
    candidate = scores(dict(b=.15, a=.05))
    assert screen.assess(reference, candidate)["pass_gate"]
    with pytest.raises(RuntimeError):
        screen.assess(reference, scores(dict(a=.05, c=.15)))


def test_small_update_control_keeps_adam_history_and_scheduler_scaling():
    from types import SimpleNamespace
    import torch
    from fsgr.research.controls import rescale_continuation_learning_rates

    p1 = torch.nn.Parameter(torch.ones(2))
    p2 = torch.nn.Parameter(torch.ones(2))
    native = torch.optim.Adam([p1], lr=.01)
    small = torch.optim.Adam([p2], lr=.01)
    a = torch.optim.lr_scheduler.LambdaLR(native, lambda step: .9 ** step)
    b = torch.optim.lr_scheduler.LambdaLR(small, lambda step: .9 ** step)
    for _ in range(3):
        for p,opt,scheduler in ((p1,native,a), (p2,small,b)):
            opt.zero_grad(); p.sum().backward(); opt.step(); scheduler.step()
    old_moment = small.state[p2]['exp_avg'].clone()
    old_counter = small.state[p2]['step'].clone()
    rescale_continuation_learning_rates(SimpleNamespace(optimizers=dict(gaussians=small),
                                                       schedulers=dict(gaussians=b)), .1)
    torch.testing.assert_close(small.state[p2]['exp_avg'], old_moment)
    torch.testing.assert_close(small.state[p2]['step'], old_counter)
    assert b.last_epoch == a.last_epoch
    for _ in range(3):
        assert small.param_groups[0]['lr'] == pytest.approx(.1*native.param_groups[0]['lr'])
        for p,opt,scheduler in ((p1,native,a), (p2,small,b)):
            opt.zero_grad(); p.sum().backward(); opt.step(); scheduler.step()


def test_finite_policy_requires_integrity_and_does_not_promote_failed_blend():
    result = dict(status="complete_discovery_only", integrity=dict(stock=dict(check=True)),
        arms={name:dict(aggregate=dict(dreamsim=value)) for name,value in
              [("stock", .1), ("residual", .09), ("wd_r", .08), ("wd_r_residual", .07)]},
        comparisons=dict(residual=dict(advance_to_replication=False),
                         wd_r=dict(advance_to_replication=True),
                         wd_r_residual=dict(advance_to_replication=True, combination_qualified=False)))
    choice = advance.decide(result, "combo")
    assert choice["action"] == "replicate" and choice["candidate"] == "wd_r"
    result["comparisons"]["wd_r"]["advance_to_replication"] = False
    choice = advance.decide(result, "combo")
    assert choice["action"] == "stability" and choice["candidate"] == "wd_r_residual"
    assert advance.decide(result, "stability")["action"] == "cycle_complete"
    result["integrity"]["stock"]["check"] = False
    assert advance.decide(result, "combo")["action"] == "stop_execution_issue"


def test_followup_preparation_is_pinned_and_does_not_reuse_wrong_scale_controls(tmp_path):
    import hashlib
    import json
    import subprocess
    controller = tmp_path / "controller"
    scripts = controller / "source/scripts"
    scripts.mkdir(parents=True)
    (scripts / "pilot.sh").write_text('#!/bin/bash\nexport PYTHONPATH=/old/source/python\narms=(stock wd_r)\n')
    parent = tmp_path / "parent"
    parent.mkdir()
    (parent / "spec.json").write_text(json.dumps(dict(run_dir=str(parent), steps=300, seed=42,
        arms=["stock","wd_r"], reference_arms=dict(stock="/old/control"), reference_artifact_sha256=dict(x="old"))))
    decision = dict(action="stability", candidate="wd_r", reason="One matched stability check")
    child = advance.prepare_child(controller, parent, decision, "combo")
    saved = json.loads((child / "spec.json").read_text())
    assert saved["learning_rate_factor"] == .1 and saved["arms"] == ["stock", "wd_r"]
    assert saved["reference_arms"] == saved["reference_artifact_sha256"] == {}
    for name,digest in saved["source_sha256"].items():
        assert hashlib.sha256((child / "source" / name).read_bytes()).hexdigest() == digest
    for name in ("pilot.sh", "canary.sh"):
        subprocess.run(["bash", "-n", str(child / "source/scripts" / name)], check=True)
    assert advance.prepare_child(controller, parent, decision, "combo") == child
