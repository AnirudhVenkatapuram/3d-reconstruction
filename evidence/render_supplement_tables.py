"""Append audit and score tables to the supplement from the bundled CSVs."""
import csv
from pathlib import Path

HERE = Path(__file__).resolve().parent


def read(name):
    with (HERE / name).open() as handle:
        return list(csv.DictReader(handle))


def table(columns, rows, *, trailing_blank=True):
    print("| " + " | ".join(columns) + " |")
    print("|" + "|".join("---" for _ in columns) + "|")
    for row in rows:
        print("| " + " | ".join(map(str, row)) + " |")
    if trailing_blank:
        print()


print(r"\clearpage" + "\n")
print("## S9. Absolute scores and full training support\n")
print("Absolute scores average targets first, then available training seeds. The R mean weights the three draws equally. PSNR is in dB. Larger PSNR and SSIM are better, and smaller DreamSim and LPIPS are better.\n")
for metric in ("dreamsim", "psnr", "ssim", "lpips"):
    rows = [r for r in read("absolute_scores.csv") if r["metric"] == metric]
    print("**" + {"dreamsim":"DreamSim", "psnr":"PSNR", "ssim":"SSIM", "lpips":"LPIPS"}[metric] + ".**\n")
    table(("Capture", "Renderer", "A", "B", "R mean", "C"),
          ((r["capture"], r["renderer"].title(), *(f'{float(r[key]):.2f}' if metric == "psnr" else
              f'{float(r[key]):.4f}' for key in ("A", "B", "random_mean", "C"))) for r in rows))

print("**Full-support DreamSim reference.** The recovery fraction divides mean matched-count gain by full-support gain, both relative to B. It is shown when the denominator is at least 0.01. The threshold is descriptive.\n")
table(("Capture", "Renderer", "Matched-count gain", "Full-support gain", "Fraction"),
      ((r["capture"], r["renderer"].title(), f'{float(r["matched_count_gain"]):.4f}',
        f'{float(r["full_support_gain"]):.4f}', f'{float(r["fraction"]):.1%}' if r["fraction"] else "—")
       for r in read("dreamsim_full_support.csv")))

print("## S10. Retained training pose statistics\n")
print("Numbers show medians and 10th–90th percentiles. Center distances are in the native reference units within each dataset. Adjacent relative rotation is computed on successive retained training images in frame order. The orientation-fit and adjacent analyses cover Princeton365.\n")


def distribution(r, key, decimals):
    if not r[key + "_median"]:
        return "—"
    mid = float(r[key + "_median"])
    lo = float(r[key + "_p10"])
    hi = float(r[key + "_p90"])
    return f"{mid:.{decimals}f} [{lo:.{decimals}f}, {hi:.{decimals}f}]"


poses = sorted(read("pose_disagreement.csv"), key=lambda row: ("t04", "35", "131", "98").index(row["capture"]))
table(("Capture", "Training cameras", "Archived center", "Archived rotation (°)"),
      ((r["capture"], r["n"], distribution(r, "archived_position", 3),
        distribution(r, "archived_rotation_deg", 2)) for r in poses))
table(("Capture", "Orientation-fit center", "Orientation-fit rotation (°)", "Adjacent relative rotation (°)"),
      ((r["capture"], distribution(r, "orientation_fit_position", 3),
        distribution(r, "orientation_fit_rotation_deg", 2), distribution(r, "adjacent_relative_deg", 2)) for r in poses))

print("## S11. Technical screen outcomes\n")
print("P35 denotes Princeton365 sequence 35 and the other sequence IDs use the same notation. NAVI rows list the screened object identity. The bundle contains full capture names.\n")
screen = read("technical_screen.csv")
table(("Capture", "Retained", "Omitted", "Scoring", "Disposition"),
      (((r["capture"].replace("new_scanning_", "P") if r["dataset"] == "Princeton365" else
         r["capture"].split("/")[1].replace("_", " ")), r["retained"], r["omitted"], r["reference_scoring_views"],
        r["disposition"].replace("training views", "training")) for r in screen))
print("## S12. Target-distance comparisons on Princeton365\n")
print("Each value averages the three seed-42 matched-count draws per target and then the targets within a distance third. Positive values indicate improvement. The six capture–renderer comparisons share images and trained models within captures.\n")
distance = {(r["scene"],r["renderer"],r["metric"],r["retained_distance_tertile"]):float(r["mean"])
            for r in read("distance_stratification.csv")}
groups = ("near","middle","far")
rows = []
for scene in ("35","131","98"):
    for renderer in ("nerfacto","splatfacto"):
        for metric,label in (("dreamsim","DreamSim"),("psnr","PSNR"),("ssim","SSIM"),("lpips","LPIPS")):
            values = [distance[scene,renderer,metric,group] for group in groups]
            assert values[2] > max(values[:2])
            rows.append((scene,renderer.title(),label,*(f"{v:+.4f}" for v in values)))
table(("Sequence","Renderer","Metric","Nearest third","Middle third","Farthest third"), rows)

print("## S13. Fixed-checkpoint query alignment\n")
print("Scores use the same evaluation pixels and terminal model weights before and after remapping A queries. B trains with reference poses. A positive remap gain indicates lower DreamSim. All four metrics and individual-view scores are in the evidence CSVs.\n")
alignment = [r for r in read("query_alignment_sensitivity.csv") if r["metric"] == "dreamsim"]
table(("Sequence","Renderer","Archived A","Remapped A","Reference B","Remap gain"),
      ((r["scene"],r["renderer"].title(),*(f'{float(r[k]):.4f}' for k in ("archived_A","remapped_A","reference_B")),
        f'{float(r["remap_gain"]):+.4f}') for r in alignment), trailing_blank=False)
