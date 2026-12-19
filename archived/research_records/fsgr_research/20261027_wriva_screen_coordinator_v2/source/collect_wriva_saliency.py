"""Record paired WRIVA validation screens without selecting on reporting views."""
from pathlib import Path
import argparse
import json

from collect_evidence_revision import assess


def qualify(frozen, native, disabled, candidate):
    comparisons = dict(vs_frozen=assess(frozen, candidate), vs_native=assess(native, candidate),
                       vs_disabled=assess(disabled, candidate))
    comparisons["qualified_for_confirmation"] = (comparisons["vs_frozen"]["mean_improved"]
        and comparisons["vs_native"]["pass_gate"] and comparisons["vs_disabled"]["pass_gate"])
    return comparisons


def collect(root, family="saliency", run_suffix="v1"):
    result = dict(status="incomplete", pose_source="WRIVA", reporting_test_scored=False,
                  protocols={}, cross_protocol_candidates=[], positive_method_claim=False)
    lines = ["# WRIVA " + family.replace("_", " ") + " continuation screen", "",
        "Validation only; DreamSim is primary (lower is better). These are continuation screens, not full training ablations.", "",
        "| Protocol | Arm | DreamSim | PSNR | SSIM | LPIPS |",
        "|---|---|---:|---:|---:|---:|"]
    for protocol in ("reconstruction", "heldout"):
        run = root / f"20261027_wriva_{family}_{protocol}_{run_suffix}"
        spec = json.loads((run / "spec.json").read_text())
        evidence_path = run / "RESULTS.json"
        evidence = json.loads(evidence_path.read_text()) if evidence_path.exists() else {}
        entry = dict(run=str(run), status=evidence.get("status", "pending"), candidates={})
        result["protocols"][protocol] = entry
        if entry["status"] != "complete_discovery_only":
            lines.append(f"| {protocol} | pending/incomplete | | | | |")
            continue
        if not all(all(checks.values()) for checks in evidence["integrity"].values()):
            raise RuntimeError("Continuation integrity failed")
        directories = {arm:Path(spec.get("reference_arms", {}).get(arm, run / arm)) for arm in spec["arms"]}
        scores = {arm:json.loads((directories[arm] / "final_validation/metrics_dreamsim.json").read_text())
                  for arm in spec["arms"]}
        frozen = json.loads((directories["stock"] / "base_validation/metrics_dreamsim.json").read_text())
        for arm, data in dict(frozen=frozen, **scores).items():
            a = data["aggregate"]
            lines.append(f'| {protocol} | {arm} | {a["dreamsim"]:.8f} | {a["psnr"]:.4f} | {a["ssim"]:.6f} | {a["lpips"]:.6f} |')
        logs = {arm:json.loads((directories[arm] / "training.json").read_text()) for arm in spec["arms"]}
        expected_overlap = 5 if protocol == "reconstruction" else 0
        expected_reporting = 10 if protocol == "reconstruction" else 0
        for train in logs.values():
            if (train["train_validation_overlap"] != expected_overlap or
                train["train_reporting_overlap"] != expected_reporting or
                train["reporting_test_scored"]):
                raise RuntimeError("Unexpected split overlap or reporting-test selection")
        entry["control_mean_dreamsim_difference"] = (scores["fsgr_disabled"]["aggregate"]["dreamsim"]
                                                       - scores["stock"]["aggregate"]["dreamsim"])
        for arm in (a for a in spec["arms"] if a not in ("stock", "fsgr_disabled")):
            if not logs[arm]["guide_cache_audit"]["train_only"]:
                raise RuntimeError("Missing training-only guide audit")
            entry["candidates"][arm] = qualify(frozen, scores["stock"], scores["fsgr_disabled"], scores[arm])
            if arm == "feature_contrast":
                row = entry["candidates"][arm]
                for control in ("saliency_rank", "rgb_edges"):
                    row["vs_" + control] = assess(scores[control], scores[arm])
                row["feature_value_qualified"] = row["qualified_for_confirmation"] and all(
                    row["vs_" + control]["pass_gate"] for control in ("saliency_rank", "rgb_edges"))
        entry["num_train"] = len(logs["stock"]["train_images"])
        entry["num_validation"] = len(logs["stock"]["validation_images"])
    if all(p["status"] == "complete_discovery_only" for p in result["protocols"].values()):
        result["status"] = "complete_validation_discovery"
        candidates = set.intersection(*(set(p["candidates"]) for p in result["protocols"].values()))
        result["cross_protocol_candidates"] = [arm for arm in sorted(candidates)
            if all(p["candidates"][arm]["qualified_for_confirmation"] for p in result["protocols"].values())]
        if "feature_contrast" in candidates:
            result["cross_protocol_feature_value_qualified"] = all(
                p["candidates"]["feature_contrast"]["feature_value_qualified"] for p in result["protocols"].values())
    lines += ["", "Status: " + result["status"], "",
        "A candidate must improve mean DreamSim over the frozen model and pass the original per-view gate versus both native and guidance-disabled continuation. A qualified discovery still requires t04 confirmation and a fresh training seed. t02/t04 are captures of the same campus, not independent sites.", "",
        "```json", json.dumps(result, indent=2), "```", ""]
    stem = "WRIVA_" + family.upper() + "_SCREEN"
    (root / (stem + ".json")).write_text(json.dumps(result, indent=2) + "\n")
    (root / (stem + ".md")).write_text("\n".join(lines))
    print(json.dumps(result, indent=2))
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--family", choices=["saliency", "guide_placement"], default="saliency")
    p.add_argument("--run-suffix", default="v1")
    args = p.parse_args()
    collect(args.root, args.family, args.run_suffix)
