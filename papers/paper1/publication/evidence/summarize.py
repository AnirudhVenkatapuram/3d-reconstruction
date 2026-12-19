"""Rebuild paired summaries from exported scores without Rivanna or third-party packages."""
import csv
import math
from collections import defaultdict
from pathlib import Path
from statistics import mean, median

HERE = Path(__file__).resolve().parent
METRICS = {"dreamsim": 1, "psnr": -1, "ssim": -1, "lpips": 1}
DRAWS = ("R1", "R2", "R3")
EXPECTED = {"WRIVA t04": 30, "Princeton365 35": 21, "Princeton365 131": 25, "Princeton365 98": 31}


def read(name):
    with (HERE / "inputs" / name).open() as handle:
        return list(csv.DictReader(handle))


def write(name, rows):
    with (HERE / name).open("w", newline="") as handle:
        writer = csv.DictWriter(handle, lineterminator="\n", fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


inputs = [(f"Princeton365 {row['scene']}", "42", row) for row in read("princeton365_seed42.csv")]
inputs += [("WRIVA t04", row["seed"], row) for row in read("wriva_seeds43_44.csv")]
inputs += [("WRIVA t04", "42", row) for row in read("wriva_seed42_random.csv")]
inputs += [("WRIVA t04", "42", row) for row in read("wriva_seed42_pilot.csv") if row["arm"] == "A"]

scores = defaultdict(dict)
for capture, seed, row in inputs:
    group = scores[capture, seed, row["renderer"], row["arm"]]
    assert row["target"] not in group
    group[row["target"]] = {metric: float(row[metric]) for metric in METRICS}

collected = {}
for filename, name_key, mean_key in (
    ("wriva_collected_contrasts.csv", "seed", "mean_loss_difference"),
    ("princeton365_collected_contrasts.csv", "scene", "mean_paired_loss_difference"),
):
    for row in read(filename):
        capture, seed = ("WRIVA t04", row[name_key]) if name_key == "seed" else (f"Princeton365 {row[name_key]}", "42")
        key = (capture, seed, row["renderer"], row["metric"], row["first"], row["second"])
        collected[key] = float(row[mean_key]), int(row["targets_favoring_second"])

summary, per_target = [], []
for capture, seed, renderer in sorted({key[:3] for key in scores}):
    for first, second in (("A", "B"), *(("B", draw) for draw in DRAWS), ("B", "C")):
        left, right = [scores[capture, seed, renderer, arm] for arm in (first, second)]
        assert set(left) == set(right) and len(left) == EXPECTED[capture]
        for metric, sign in METRICS.items():
            row = dict(capture=capture, seed=seed, renderer=renderer, metric=metric, first=first, second=second)
            values = {target: sign * (left[target][metric] - right[target][metric]) for target in sorted(left)}
            assert all(math.isfinite(value) for value in values.values())
            average = mean(values.values())
            favorable = sum(value > 0 for value in values.values())
            reference = collected.get(tuple(row.values()))
            if reference:
                assert math.isclose(average, reference[0], abs_tol=1e-12) and favorable == reference[1]
            summary.append(dict(row, mean=average, median=median(values.values()),
                                improved=favorable, tied=sum(v == 0 for v in values.values()),
                                targets=len(values), fraction_improved=favorable / len(values)))
            per_target.extend(dict(row, target=target, improvement=value) for target, value in values.items())

primary = [row for row in summary if row["first"] == "B" and row["second"] in DRAWS]
assert len(primary) == 144 and all(row["mean"] > 0 for row in primary)
assert set(row["capture"] for row in primary) == set(EXPECTED)
write("paired_summary.csv", summary)
write("per_target_deltas.csv", per_target)
print("Verified all 144 primary metric contrasts against the original collectors.")
for capture in EXPECTED:
    for renderer in ("nerfacto", "splatfacto"):
        rows = [r for r in primary if (r["capture"], r["renderer"], r["metric"]) == (capture, renderer, "dreamsim")]
        poses = [r["mean"] for r in summary if (r["capture"], r["renderer"], r["metric"], r["first"]) == (capture, renderer, "dreamsim", "A")]
        formatted = [f'{min(vals):+.4f} to {max(vals):+.4f}' for vals in (poses, [r["mean"] for r in rows], [r["median"] for r in rows])]
        counts = [r["improved"] for r in rows]
        print(capture, renderer, *formatted, f'{min(counts)}–{max(counts)}/{EXPECTED[capture]}', sep=" | ")

absolute = []
recovery = []
for capture in EXPECTED:
    for renderer in ("nerfacto", "splatfacto"):
        seeds = sorted({key[1] for key in scores if key[:3:2] == (capture, renderer)})
        for metric, sign in METRICS.items():
            def arm_mean(arms):
                return mean(mean(row[metric] for row in scores[capture, seed, renderer, arm].values())
                            for seed in seeds for arm in arms)
            vals = {arm: arm_mean((arm,)) for arm in ("A", "B", *DRAWS, "C")}
            random_mean = mean(vals[a] for a in DRAWS)
            absolute.append(dict(capture=capture, renderer=renderer, metric=metric, seeds="/".join(seeds),
                                 **vals, random_mean=random_mean))
            if metric == "dreamsim":
                gain = sign * (vals["B"] - random_mean)
                full_gain = sign * (vals["B"] - vals["C"])
                recovery.append(dict(capture=capture, renderer=renderer, matched_count_gain=gain,
                                     full_support_gain=full_gain, fraction=gain / full_gain if full_gain >= 0.01 else ""))
write("absolute_scores.csv", absolute)
write("dreamsim_full_support.csv", recovery)
