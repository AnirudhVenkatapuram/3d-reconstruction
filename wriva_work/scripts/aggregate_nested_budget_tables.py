#!/usr/bin/env python3
"""
Aggregate nested capture-budget Paper 1 tables (100% / 90% / 75%).

Same locked val/test stems across budgets — only |train| differs. Emits
Markdown + CSV under wriva_work/ and results/, including mean±std when
``*_std`` keys or per_image lists are present. Also writes paired-contrast
markdown on shared stems. Does NOT compare to interleaved topology results
(different test stems).

  python aggregate_nested_budget_tables.py
  python aggregate_nested_budget_tables.py --dreamsim-type open_clip_vitb32
"""
from __future__ import annotations

import argparse
import csv
import getpass
import json
import math
import os
import statistics
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple


# Factorial core only (FSGR is appendix / outside 3×2).
ROW_SPECS: List[Tuple[int, str, str, str, str]] = [
    (1, "WRIVA + NeRF", "WRIVA export", "Nerfacto", "nerfacto_explicit_{label}"),
    (2, "WRIVA + 3DGS", "WRIVA export", "Splatfacto", "splatfacto_explicit_{label}"),
    (3, "COLMAP + NeRF", "COLMAP SfM", "Nerfacto", "colmap_nerf_explicit_{label}"),
    (4, "COLMAP + 3DGS", "COLMAP SfM", "Splatfacto", "colmap_splat_explicit_{label}"),
    (5, "VGGT + NeRF", "VGGT feedforward", "Nerfacto", "vggt_nerf_explicit_{label}"),
    (6, "VGGT + 3DGS", "VGGT feedforward", "Splatfacto", "vggt_splat_explicit_{label}"),
]

APPENDIX_FSGR = (7, "FSGR (appendix)", "WRIVA + VGGT features", "FSGR", "fsgr_explicit_{label}")

# Paired contrasts at nested_100 (and same-stem across methods).
PAIRED_CONTRASTS: List[Tuple[str, int, int]] = [
    ("WRIVA splat vs COLMAP splat", 2, 4),
    ("WRIVA NeRF vs WRIVA splat", 1, 2),
]


def find_json(metrics_dir: Path, prefix: str, dreamsim_type: str) -> Optional[Path]:
    typed = sorted(
        metrics_dir.glob(f"{prefix}_*_with_dreamsim*{dreamsim_type}*.json"),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    if typed:
        return typed[0]
    with_ds = sorted(
        metrics_dir.glob(f"{prefix}_*_with_dreamsim*.json"),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    if with_ds:
        return with_ds[0]
    matches = sorted(
        [p for p in metrics_dir.glob(f"{prefix}_*.json") if "_with_dreamsim" not in p.name],
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    return matches[0] if matches else None


def load_metrics_payload(path: Optional[Path]) -> Dict[str, Any]:
    if path is None or not path.is_file():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def load_agg(payload: Dict[str, Any]) -> Dict[str, Any]:
    if not payload:
        return {}
    return payload.get("aggregate", payload)


def num(agg: Dict[str, Any], key: str) -> Optional[float]:
    v = agg.get(key)
    if v is None:
        return None
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def _population_std(vals: Sequence[float]) -> Optional[float]:
    if len(vals) < 1:
        return None
    if len(vals) == 1:
        return 0.0
    return float(statistics.pstdev(vals))


def metric_mean_std(
    payload: Dict[str, Any], mean_key: str, std_key: str
) -> Tuple[Optional[float], Optional[float]]:
    """Prefer aggregate mean/*_std; else compute from per_image."""
    agg = load_agg(payload)
    mean_v = num(agg, mean_key)
    if mean_v is None and mean_key == "dreamsim":
        mean_v = num(agg, "dream_sim")
    std_v = num(agg, std_key)
    if std_v is None and mean_key == "dreamsim":
        std_v = num(agg, "dream_sim_std")

    per = payload.get("per_image") or []
    if per:
        vals: List[float] = []
        for row in per:
            if not isinstance(row, dict):
                continue
            v = row.get(mean_key)
            if v is None and mean_key == "dreamsim":
                v = row.get("dream_sim")
            if v is None:
                continue
            try:
                vals.append(float(v))
            except (TypeError, ValueError):
                continue
        if vals:
            if mean_v is None:
                mean_v = float(sum(vals) / len(vals))
            if std_v is None:
                std_v = _population_std(vals)
    return mean_v, std_v


def fmt(v: Optional[float], digits: int = 3) -> str:
    if v is None:
        return "—"
    return f"{v:.{digits}f}"


def fmt_pm(mean: Optional[float], std: Optional[float], digits: int = 3) -> str:
    if mean is None:
        return "—"
    if std is None or (isinstance(std, float) and math.isnan(std)):
        return f"{mean:.{digits}f}"
    return f"{mean:.{digits}f} ± {std:.{digits}f}"


def load_per_image_by_stem(path: Optional[Path]) -> Dict[str, Dict[str, Any]]:
    if path is None or not path.is_file():
        return {}
    data = json.loads(path.read_text(encoding="utf-8"))
    out: Dict[str, Dict[str, Any]] = {}
    for r in data.get("per_image") or []:
        stem = r.get("image_stem")
        if stem:
            out[str(stem)] = r
    return out


def collect_pack(
    pack: Path, label: str, dreamsim_type: str, include_fsgr: bool
) -> List[Dict[str, Any]]:
    metrics_dir = pack / "metrics_eval_locked_v2_explicit_split"
    specs = list(ROW_SPECS)
    if include_fsgr:
        specs.append(APPENDIX_FSGR)
    rows: List[Dict[str, Any]] = []
    for row, method, pose, renderer, tmpl in specs:
        prefix = tmpl.format(label=label)
        jpath = find_json(metrics_dir, prefix, dreamsim_type) if metrics_dir.is_dir() else None
        payload = load_metrics_payload(jpath)
        psnr, psnr_std = metric_mean_std(payload, "psnr", "psnr_std")
        ssim, ssim_std = metric_mean_std(payload, "ssim", "ssim_std")
        lpips, lpips_std = metric_mean_std(payload, "lpips", "lpips_std")
        dreamsim, dreamsim_std = metric_mean_std(payload, "dreamsim", "dreamsim_std")
        rows.append(
            {
                "row": row,
                "method": method,
                "pose_source": pose,
                "renderer": renderer,
                "psnr": psnr,
                "psnr_std": psnr_std,
                "ssim": ssim,
                "ssim_std": ssim_std,
                "lpips": lpips,
                "lpips_std": lpips_std,
                "dreamsim": dreamsim,
                "dreamsim_std": dreamsim_std,
                "json": str(jpath) if jpath else "",
                "json_path": jpath,
            }
        )
    return rows


def write_markdown(rows: List[Dict[str, Any]], title: str, out: Path) -> None:
    lines = [
        f"# {title}",
        "",
        "Nested capture budget: **identical** val/test stems; only training-pool size changes.",
        "Primary metric: **DreamSim** (open_clip_vitb32). Factorial core is 3×2 (FSGR appendix if present).",
        "Cells are **mean ± std** over the locked test set (from aggregate `*_std` or per_image).",
        "",
        "| Row | Method | Pose | Renderer | PSNR ↑ | SSIM ↑ | LPIPS ↓ | DreamSim ↓ |",
        "|-----|--------|------|----------|--------|--------|---------|------------|",
    ]
    for r in rows:
        lines.append(
            f"| {r['row']} | {r['method']} | {r['pose_source']} | {r['renderer']} | "
            f"{fmt_pm(r['psnr'], r['psnr_std'], 2)} | "
            f"{fmt_pm(r['ssim'], r['ssim_std'], 3)} | "
            f"{fmt_pm(r['lpips'], r['lpips_std'], 3)} | "
            f"{fmt_pm(r['dreamsim'], r['dreamsim_std'], 3)} |"
        )
    lines.append("")
    out.write_text("\n".join(lines), encoding="utf-8")


def write_csv(rows: List[Dict[str, Any]], out: Path, with_std: bool = False) -> None:
    if with_std:
        fields = [
            "row",
            "method",
            "pose_source",
            "renderer",
            "psnr",
            "psnr_std",
            "ssim",
            "ssim_std",
            "lpips",
            "lpips_std",
            "dreamsim",
            "dreamsim_std",
            "json",
        ]
    else:
        fields = ["row", "method", "pose_source", "renderer", "psnr", "ssim", "lpips", "dreamsim", "json"]
    with out.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in rows:
            row_out: Dict[str, Any] = {
                "row": r["row"],
                "method": r["method"],
                "pose_source": r["pose_source"],
                "renderer": r["renderer"],
                "psnr": "" if r["psnr"] is None else f"{r['psnr']:.6f}",
                "ssim": "" if r["ssim"] is None else f"{r['ssim']:.6f}",
                "lpips": "" if r["lpips"] is None else f"{r['lpips']:.6f}",
                "dreamsim": "" if r["dreamsim"] is None else f"{r['dreamsim']:.6f}",
                "json": r["json"],
            }
            if with_std:
                for k in ("psnr_std", "ssim_std", "lpips_std", "dreamsim_std"):
                    row_out[k] = "" if r[k] is None else f"{r[k]:.6f}"
            w.writerow(row_out)


def write_budget_ladder_md(
    by_budget: Dict[str, List[Dict[str, Any]]], out: Path
) -> None:
    """Paired-style summary: same method across nested budgets (valid to compare)."""
    lines = [
        "# Nested budget ladder (same test stems)",
        "",
        "DreamSim ↓ by method across **nested** 100% / 90% / 75% train subsets (mean ± std).",
        "Do **not** mix these with interleaved topology numbers.",
        "",
        "| Method | DreamSim 100% | DreamSim 90% | DreamSim 75% |",
        "|--------|---------------|--------------|--------------|",
    ]
    n = len(by_budget["100"])
    for i in range(n):
        r100 = by_budget["100"][i]
        r90 = by_budget["90"][i]
        r75 = by_budget["75"][i]
        lines.append(
            f"| {r100['method']} | "
            f"{fmt_pm(r100['dreamsim'], r100['dreamsim_std'])} | "
            f"{fmt_pm(r90['dreamsim'], r90['dreamsim_std'])} | "
            f"{fmt_pm(r75['dreamsim'], r75['dreamsim_std'])} |"
        )
    lines.append("")
    out.write_text("\n".join(lines), encoding="utf-8")


def _paired_summary(
    ma: Dict[str, Dict[str, Any]], mb: Dict[str, Dict[str, Any]], metric: str
) -> Optional[Dict[str, float]]:
    common = sorted(set(ma) & set(mb))
    if not common:
        return None
    da: List[float] = []
    db: List[float] = []
    deltas: List[float] = []
    for stem in common:
        va = ma[stem].get(metric)
        vb = mb[stem].get(metric)
        if va is None and metric == "dreamsim":
            va = ma[stem].get("dream_sim")
        if vb is None and metric == "dreamsim":
            vb = mb[stem].get("dream_sim")
        if va is None or vb is None:
            continue
        fa, fb = float(va), float(vb)
        da.append(fa)
        db.append(fb)
        deltas.append(fb - fa)
    if not deltas:
        return None
    return {
        "n": float(len(deltas)),
        "mean_a": float(sum(da) / len(da)),
        "mean_b": float(sum(db) / len(db)),
        "mean_delta": float(sum(deltas) / len(deltas)),
        "std_delta": float(_population_std(deltas) or 0.0),
        "median_delta": float(statistics.median(deltas)),
    }


def write_paired_contrasts_md(
    rows100: List[Dict[str, Any]], out: Path
) -> None:
    """Compare key method pairs on identical test stems (nested_100)."""
    by_row = {int(r["row"]): r for r in rows100}
    lines = [
        "# Nested paired contrasts (same test stems)",
        "",
        "Paired per-image deltas on the **intersection** of `image_stem` at "
        "**nested_100** (locked val/test). Positive Δ = method B − method A.",
        "Uses the same stem-intersection logic as `paired_stems_metrics.py`.",
        "",
    ]
    for title, row_a, row_b in PAIRED_CONTRASTS:
        ra = by_row.get(row_a)
        rb = by_row.get(row_b)
        lines.append(f"## {title}")
        lines.append("")
        if not ra or not rb or not ra.get("json_path") or not rb.get("json_path"):
            lines.append("_Missing metrics JSON for one or both rows._")
            lines.append("")
            continue
        ma = load_per_image_by_stem(ra["json_path"])
        mb = load_per_image_by_stem(rb["json_path"])
        common = sorted(set(ma) & set(mb))
        lines.append(
            f"- **A:** row {row_a} `{ra['method']}`  "
            f"· **B:** row {row_b} `{rb['method']}`"
        )
        lines.append(f"- Paired stems: **{len(common)}** "
                     f"(A-only {len(set(ma) - set(mb))}, B-only {len(set(mb) - set(ma))})")
        lines.append("")
        lines.append(
            "| Metric | mean A | mean B | mean Δ (B−A) | std Δ | median Δ |"
        )
        lines.append(
            "|--------|--------|--------|--------------|-------|----------|"
        )
        for metric, digits in (("psnr", 2), ("ssim", 3), ("lpips", 3), ("dreamsim", 3)):
            s = _paired_summary(ma, mb, metric)
            if s is None:
                lines.append(f"| {metric} | — | — | — | — | — |")
            else:
                lines.append(
                    f"| {metric} | {s['mean_a']:.{digits}f} | {s['mean_b']:.{digits}f} | "
                    f"{s['mean_delta']:.{digits}f} | {s['std_delta']:.{digits}f} | "
                    f"{s['median_delta']:.{digits}f} |"
                )
        lines.append("")
        # Per-stem DreamSim table (compact)
        if common:
            lines.append("<details><summary>Per-stem DreamSim (paired)</summary>")
            lines.append("")
            lines.append("| image_stem | DreamSim A | DreamSim B | Δ |")
            lines.append("|------------|------------|------------|---|")
            for stem in common:
                va = ma[stem].get("dreamsim", ma[stem].get("dream_sim"))
                vb = mb[stem].get("dreamsim", mb[stem].get("dream_sim"))
                if va is None or vb is None:
                    continue
                fa, fb = float(va), float(vb)
                lines.append(f"| {stem} | {fa:.3f} | {fb:.3f} | {fb - fa:+.3f} |")
            lines.append("")
            lines.append("</details>")
            lines.append("")
    out.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dreamsim-type", type=str, default="open_clip_vitb32")
    ap.add_argument("--include-fsgr", action="store_true")
    ap.add_argument("--pack100", type=Path, default=None)
    ap.add_argument("--pack90", type=Path, default=None)
    ap.add_argument("--pack75", type=Path, default=None)
    ap.add_argument("--out-dir", type=Path, default=None)
    ap.add_argument("--results-dir", type=Path, default=None)
    args = ap.parse_args()

    user = os.environ.get("USER") or getpass.getuser()
    exports = Path(f"/scratch/{user}/wriva/wriva_work_exports")
    pack100 = args.pack100 or (exports / "t02_v01_s00_input_nested_100")
    pack90 = args.pack90 or (exports / "t02_v01_s00_input_nested_90")
    pack75 = args.pack75 or (exports / "t02_v01_s00_input_nested_75")
    wriva_work = Path(__file__).resolve().parent.parent
    out_dir = args.out_dir or wriva_work
    results_dir = args.results_dir or (wriva_work.parent / "results")
    out_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)

    by_budget: Dict[str, List[Dict[str, Any]]] = {}
    for budget, pack, label in (
        ("100", pack100, "nested_100pct"),
        ("90", pack90, "nested_90pct"),
        ("75", pack75, "nested_75pct"),
    ):
        rows = collect_pack(pack, label, args.dreamsim_type, args.include_fsgr)
        by_budget[budget] = rows
        title = f"Paper table — nested {budget}% train (locked val/test)"
        write_markdown(rows, title, out_dir / f"PAPER_TABLE_NESTED_{budget}PCT.md")
        write_csv(rows, results_dir / f"paper_table_nested_{budget}pct.csv", with_std=False)
        write_csv(
            rows,
            results_dir / f"paper_table_nested_{budget}pct_with_std.csv",
            with_std=True,
        )
        n_ok = sum(1 for r in rows if r["json"])
        n_std = sum(1 for r in rows if r.get("psnr_std") is not None)
        print(
            f"  nested_{budget}pct: {n_ok}/{len(rows)} rows with metrics JSON "
            f"({n_std} with std) ({pack})"
        )

    write_budget_ladder_md(by_budget, out_dir / "PAPER_TABLE_NESTED_BUDGET_LADDER.md")
    write_paired_contrasts_md(
        by_budget["100"], out_dir / "PAPER_TABLE_NESTED_PAIRED_CONTRASTS.md"
    )
    print(f"Wrote nested tables under {out_dir} and {results_dir}")


if __name__ == "__main__":
    main()
