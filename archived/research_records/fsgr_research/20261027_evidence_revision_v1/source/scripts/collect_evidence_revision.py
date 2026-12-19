"""Apply fixed validation screening rules; keep failures and missing arms visible."""
import json
from pathlib import Path
import sys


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
    for arm in ("stock", "residual", "wd_r"):
        final = run / arm / "final_validation/metrics_dreamsim.json"
        training = run / arm / "training.json"
        baseline = run / arm / "base_validation/metrics_dreamsim.json"
        if not all(x.exists() for x in (final, training, baseline)):
            result["arms"][arm] = dict(status="missing_or_failed")
            continue
        train = json.loads(training.read_text())
        result["arms"][arm] = dict(status="complete", training_seconds=train["seconds"],
                                  aggregate=json.loads(final.read_text())["aggregate"])
    if all(row["status"] == "complete" for row in result["arms"].values()):
        stock = json.loads((run / "stock/final_validation/metrics_dreamsim.json").read_text())
        shared = json.loads((run / "stock/base_validation/metrics_dreamsim.json").read_text())
        for arm in ("residual", "wd_r"):
            initial = json.loads((run / arm / "base_validation/metrics_dreamsim.json").read_text())
            paired = assess(shared, initial)
            if any(abs(x["dreamsim"] - y["dreamsim"]) > 1e-5 for x,y in zip(shared["per_image"], initial["per_image"])):
                raise RuntimeError("Shared-checkpoint baseline parity failed")
            final = json.loads((run / arm / "final_validation/metrics_dreamsim.json").read_text())
            result["comparisons"][arm] = dict(vs_native=assess(stock, final), vs_frozen=assess(shared, final))
        result["status"] = "complete_discovery_only"
    (run / "RESULTS.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
    return result


if __name__ == "__main__":
    collect(Path(sys.argv[1]))
