"""Apply fixed validation screening rules; keep failures and missing arms visible."""
import json
from pathlib import Path
import sys


def write_tables(run, result, directories):
    import csv
    lines = ["# Validation discovery screen", "", "Lower DreamSim/LPIPS and higher PSNR/SSIM are better.",
             "Selection uses explicit validation views; training overlap is recorded per protocol. No reporting-test selection.", "",
             "| Option | DreamSim | PSNR | SSIM | LPIPS | Update/checkpoint seconds | Gaussians |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    shared_file = directories["stock"] / "base_validation/metrics_dreamsim.json"
    shared = json.loads(shared_file.read_text()) if shared_file.exists() else None
    if shared:
        a = shared["aggregate"]
        lines.append(f'| Frozen base | {a["dreamsim"]:.8f} | {a["psnr"]:.4f} | {a["ssim"]:.6f} | {a["lpips"]:.6f} | 0 | {result["arms"]["stock"].get("initial_gaussians", "pending")} |')
    table = []
    for arm, summary in result["arms"].items():
        if summary["status"] != "complete":
            lines.append(f"| {arm} | missing/failed | | | | | |")
            continue
        a = summary["aggregate"]
        lines.append(f'| {arm} | {a["dreamsim"]:.8f} | {a["psnr"]:.4f} | {a["ssim"]:.6f} | {a["lpips"]:.6f} | {summary["training_seconds"]:.2f} | {summary.get("final_gaussians", "unrecorded")} |')
        final = json.loads((directories[arm] / "final_validation/metrics_dreamsim.json").read_text())
        table.extend(dict(option=arm, **{k:row[k] for k in ("image_stem", "dreamsim", "psnr", "ssim", "lpips")}) for row in final["per_image"])
    lines += ["", "Status: " + result["status"] + ". This is one base training seed and one update-order seed.",
              "", "## Fixed advancement gates", "", "```json", json.dumps(result.get("comparisons", {}), indent=2), "```", "",
              "Time covers the update loop and checkpoint writing; startup, validation and metric extraction are excluded.",
              "This is not a matched-wall-time comparison or an efficiency claim."]
    (run / "RESULTS.md").write_text("\n".join(lines) + "\n")
    if table:
        with (run / "per_view.csv").open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(table[0]))
            writer.writeheader()
            writer.writerows(table)


def assess(reference, candidate):
    base = {r["image_stem"]:r for r in reference["per_image"]}
    current = {r["image_stem"]:r for r in candidate["per_image"]}
    if base.keys() != current.keys():
        raise RuntimeError("Mismatched validation views")
    worse = []
    no_worse = 0
    for name, row in current.items():
        change = row["dreamsim"] - base[name]["dreamsim"]
        no_worse += change <= 1e-8
        if change > max(.001, .05 * base[name]["dreamsim"]):
            worse.append(dict(image=name, change=change))
    fraction = no_worse / len(base)
    improved = candidate["aggregate"]["dreamsim"] < reference["aggregate"]["dreamsim"]
    return dict(mean_improved=improved, fraction_not_worse=fraction, large_regressions=worse,
                pass_gate=improved and fraction >= .8 and not worse)


def collect(run):
    result = dict(status="incomplete", arms={}, comparisons={}, positive_quality_claim=False)
    spec_path = run / "spec.json"
    spec = json.loads(spec_path.read_text()) if spec_path.exists() else {}
    arms = spec.get("arms", ["stock", "residual", "wd_r"])
    directories = {arm:Path(spec.get("reference_arms", {}).get(arm, run / arm)) for arm in arms}
    if spec.get("reference_pending_artifacts"):
        import hashlib
        receipt_path = run / "REFERENCE_OUTPUT_SHA256.json"
        pinned = json.loads(receipt_path.read_text()) if receipt_path.exists() else {}
        for filename in spec["reference_pending_artifacts"]:
            path = Path(filename)
            if not path.exists():
                continue
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            if filename in pinned and pinned[filename] != digest:
                raise RuntimeError("A finalized reference output changed: " + filename)
            pinned[filename] = digest
        receipt_path.write_text(json.dumps(pinned, indent=2) + "\n")
    for filename, digest in spec.get("reference_artifact_sha256", {}).items():
        import hashlib
        if hashlib.sha256(Path(filename).read_bytes()).hexdigest() != digest:
            raise RuntimeError("A recorded control artifact changed: " + filename)
    training = {}
    for arm in arms:
        final = directories[arm] / "final_validation/metrics_dreamsim.json"
        training_path = directories[arm] / "training.json"
        baseline = directories[arm] / "base_validation/metrics_dreamsim.json"
        if not all(x.exists() for x in (final, training_path, baseline)):
            result["arms"][arm] = dict(status="missing_or_failed")
            continue
        train = json.loads(training_path.read_text())
        training[arm] = train
        result["arms"][arm] = dict(status="complete", training_seconds=train["seconds"],
                                  initial_gaussians=train["gaussians"], final_gaussians=train.get("final_gaussians",train["gaussians"]),
                                  aggregate=json.loads(final.read_text())["aggregate"])
    if all(row["status"] == "complete" for row in result["arms"].values()):
        audit = {}
        native = training["stock"]
        for arm, train in training.items():
            audit[arm] = dict(
                same_source=train["source_checkpoint"] == native["source_checkpoint"],
                same_gaussian_count=train["gaussians"] == native["gaussians"],
                same_initial_adam=train["optimizer_before"] == native["optimizer_before"],
                same_final_adam_counters=train["optimizer_after"] == native["optimizer_after"],
                same_camera_sequence=[x["image"] for x in train["log"]] == [x["image"] for x in native["log"]],
                same_training_images=train["train_images"] == native["train_images"],
                same_validation_images=train["validation_images"] == native["validation_images"],
                all_steps_recorded=len(train["log"]) == train["steps"] == spec.get("steps",300),
                density_target_reached=(not train.get("density_refinement",False) or
                                        train["final_gaussians"] == train["density_budget"]),
                reporting_test_not_scored=not train["reporting_test_scored"],
                reporting_test_evaluator_not_loaded=not train["reporting_test_evaluator_loaded"],
            )
        result["integrity"] = audit
        if not all(all(checks.values()) for checks in audit.values()):
            raise RuntimeError("Matched-continuation integrity audit failed")
        stock = json.loads((directories["stock"] / "final_validation/metrics_dreamsim.json").read_text())
        shared = json.loads((directories["stock"] / "base_validation/metrics_dreamsim.json").read_text())
        for arm in (a for a in arms if a != "stock"):
            initial = json.loads((directories[arm] / "base_validation/metrics_dreamsim.json").read_text())
            assess(shared, initial)  # Validate identical per-view membership.
            initial_by_name = {x["image_stem"]:x for x in initial["per_image"]}
            if any(abs(x["dreamsim"] - initial_by_name[x["image_stem"]]["dreamsim"]) > 1e-5 for x in shared["per_image"]):
                raise RuntimeError("Shared-checkpoint baseline parity failed")
            final = json.loads((directories[arm] / "final_validation/metrics_dreamsim.json").read_text())
            result["comparisons"][arm] = dict(vs_native=assess(stock, final), vs_frozen=assess(shared, final))
            row = result["comparisons"][arm]
            row["advance_to_replication"] = row["vs_native"]["pass_gate"] and row["vs_frozen"]["mean_improved"]
            if "fsgr_disabled" in directories and arm != "fsgr_disabled":
                reference = json.loads((directories["fsgr_disabled"] / "final_validation/metrics_dreamsim.json").read_text())
                row["vs_disabled"] = assess(reference, final)
                row["advance_to_replication"] &= row["vs_disabled"]["pass_gate"]
            if arm == "feature_contrast":
                for control in ("saliency_rank", "rgb_edges"):
                    reference = json.loads((directories[control] / "final_validation/metrics_dreamsim.json").read_text())
                    row["vs_" + control] = assess(reference, final)
                row["feature_value_qualified"] = row["advance_to_replication"] and all(
                    row["vs_" + control]["pass_gate"] for control in ("saliency_rank", "rgb_edges"))
            if arm == "guided_allocation":
                reference = json.loads((directories["native_allocation"] / "final_validation/metrics_dreamsim.json").read_text())
                row["vs_native_allocation"] = assess(reference, final)
                row["allocation_qualified"] = row["advance_to_replication"] and row["vs_native_allocation"]["pass_gate"]
            if arm == "wd_r_residual" and all(single in directories for single in ("residual", "wd_r")):
                for single in ("residual", "wd_r"):
                    reference = json.loads((directories[single] / "final_validation/metrics_dreamsim.json").read_text())
                    row["vs_" + single] = assess(reference, final)
                row["combination_qualified"] = row["advance_to_replication"] and all(
                    row["vs_" + single]["pass_gate"] for single in ("residual", "wd_r"))
        result["status"] = "complete_discovery_only"
        if all(arm in result["arms"] for arm in ("stock", "residual", "wd_r", "wd_r_residual")):
            scores = {arm:row["aggregate"]["dreamsim"] for arm,row in result["arms"].items()}
            result["interaction"] = dict(
                dreamsim_difference=scores["wd_r_residual"] - scores["wd_r"] - scores["residual"] + scores["stock"],
                formula="combined - WD_R - VGGT + native", negative_favors_complementarity=True,
                interpretation="Descriptive contrast on one base/update-order seed; not a significance test.")
    (run / "RESULTS.json").write_text(json.dumps(result, indent=2) + "\n")
    write_tables(run, result, directories)
    if result["status"] == "complete_discovery_only":
        import importlib.util
        helper = Path(__file__).with_name("make_evidence_panels.py")
        if helper.exists():
            module_spec = importlib.util.spec_from_file_location("evidence_panels", helper)
            module = importlib.util.module_from_spec(module_spec)
            module_spec.loader.exec_module(module)
            result["human_review"] = module.make_panels(run)
            (run / "RESULTS.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
    return result


if __name__ == "__main__":
    collect(Path(sys.argv[1]))
