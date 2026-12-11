"""Collect the declared pilot without promoting, scoring tests, or dropping failures."""
import argparse
import datetime
import hashlib
import json
import math
from pathlib import Path
import statistics


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def collect(plan_path):
    plan = read(plan_path)
    stage = Path(plan["stage"])
    assert sha(plan_path) == read(stage / "execution.json")["plan_sha256"]
    rows = []
    for task in plan["tasks"]:
        case = Path(plan["cases"][task["case"]])
        spec = read(case / "spec.json")
        assert sha(case / "spec.json") == plan["case_spec_sha256"][task["case"]]
        output = case / task["arm"]
        row = dict(task=task, output=str(output), updates=spec["full_steps"], capture_budget_percent=spec["capture_budget_percent"], settings=spec["arms"][task["arm"]],
                   evaluation_images_intentionally_in_training=spec.get("evaluation_images_intentionally_in_training", False))
        failures = {name: read(output / name) for name in ["RESOURCE_FAILURE.json", "EXECUTION_FAILURE.json"] if (output / name).exists()}
        if failures:
            row.update(status="failure_preserved", failures=failures)
        elif not (output / "component_audit.json").exists():
            row["status"] = "not_complete"
        elif not (output / "validation/metrics_dreamsim.json").exists():
            row["status"] = "validation_not_complete"
        else:
            audit = read(output / "component_audit.json")
            metrics = read(output / "validation/metrics_dreamsim.json")
            assert audit["status"] == "passed" and audit["iterations"] == spec["full_steps"]
            assert metrics["step"] == spec["full_steps"] - 1 and metrics["split"] == "validation"
            assert not metrics["reporting_test_scored"] and not audit["reporting_test_scored"]
            expected = {Path(name).stem for name in read(Path(spec["pack"]) / "transforms.json")["val_filenames"]}
            assert {item["image_stem"] for item in metrics["per_image"]} == expected
            assert len(metrics["per_image"]) == len(expected)
            assert all(math.isfinite(item[key]) for item in metrics["per_image"] for key in ["dreamsim", "psnr", "ssim", "lpips"])
            row.update(status="complete", aggregate=metrics["aggregate"], per_image=metrics["per_image"],
                       audit_sha256=sha(output / "component_audit.json"), validation_sha256=sha(output / "validation/metrics_dreamsim.json"),
                       final_gaussians=audit["final_gaussians"], seconds=audit["seconds"], peak_allocated_bytes=audit["peak_allocated_bytes"],
                       feature_gradient_audit=audit["statistics"]["feature_gradient_audit"],
                       initial_state=read(output / "initial_state_audit.json"))
        rows.append(row)
    screen = [row for row in rows if row["task"]["case"] == "screen100"]
    controls = {row["task"]["arm"]: row for row in screen if row["task"]["arm"] in ["native", "disabled"] and row["status"] == "complete"}
    initial_equal = None
    if len(controls) == 2:
        initial_equal = controls["native"]["initial_state"] == controls["disabled"]["initial_state"]
    for candidate in screen:
        if candidate["status"] != "complete":
            continue
        candidate["paired_validation_deltas"] = {}
        for name, control in controls.items():
            assert candidate["updates"] == control["updates"]
            reference = {row["image_stem"]: row for row in control["per_image"]}
            deltas = []
            for row in candidate["per_image"]:
                baseline = reference[row["image_stem"]]
                assert row["source_sha256"] == baseline["source_sha256"]
                deltas.append(dict(image_stem=row["image_stem"], **{key: row[key] - baseline[key] for key in ["dreamsim", "psnr", "ssim", "lpips"]}))
            candidate["paired_validation_deltas"][name] = dict(per_image=deltas, mean={key: statistics.mean(row[key] for row in deltas) for key in ["dreamsim", "psnr", "ssim", "lpips"]},
                initial_state_matches=candidate["initial_state"] == control["initial_state"])
    candidates = [row for row in screen if row["status"] == "complete" and row["task"]["arm"] not in ["native", "disabled"]]
    ranking = sorted(candidates, key=lambda row: (row["aggregate"]["dreamsim"], row["settings"]["beta"], row["settings"]["density"], row["settings"].get("saliency_l1_lambda", 1.), row["task"]["arm"]))
    ranking = [dict(arm=row["task"]["arm"], dreamsim=row["aggregate"]["dreamsim"],
                    numerically_better_than_both_controls=(len(controls) == 2 and all(row["aggregate"]["dreamsim"] < control["aggregate"]["dreamsim"] for control in controls.values()))) for row in ranking]
    result = dict(tag=plan["tag"], collected_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(), plan_sha256=sha(plan_path),
                  rows=rows, screen_initial_native_disabled_equal=initial_equal, exploratory_priority_ranking=ranking,
                  full30k_promotion_authorized=False, reduced_fsgr_configuration_declared=False,
                  independent_validation=plan.get("independent_validation", True), scope=plan.get("scope", "Heldout validation-only screening and native reduced-budget baselines"),
                  reporting_test_scored=False, positive_method_claim=False,
                  warning=("3k screen and30k reduced-native endpoints are different experiments; no cross-budget quality claim, no winner qualification, no automatic promotion" if screen else "Native recreation baselines only; targets intentionally observed, no independent validation or missing-view claim; no selected FSGR budget run"))
    (stage / "PILOT_RESULTS.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    args = parser.parse_args()
    result = collect(args.plan)
    print(json.dumps(dict(status_counts={status: sum(row["status"] == status for row in result["rows"]) for status in sorted({row["status"] for row in result["rows"]})}, ranking=result["exploratory_priority_ranking"]), indent=2))
