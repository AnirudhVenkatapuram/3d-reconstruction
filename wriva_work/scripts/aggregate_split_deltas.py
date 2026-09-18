#!/usr/bin/env python3
"""
Topology ablation tables: contiguous (nested-style) vs interleaved holdout.

IMPORTANT: These protocols score DIFFERENT test stems. Deltas are for
topology narrative only — never treat them as nested capture-budget effects.
For nested 100/90/75 tables use aggregate_nested_budget_tables.py instead.

  python aggregate_split_deltas.py
  python aggregate_split_deltas.py --dreamsim-type open_clip_vitb32
"""
from __future__ import annotations

import argparse
import getpass
import csv
import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


ROW_SPECS: List[Tuple[int, str, str]] = [
    # row, method, prefix template with {label}
    (1, "WRIVA + NeRF", "nerfacto_explicit_{label}"),
    (2, "WRIVA + 3DGS", "splatfacto_explicit_{label}"),
    (3, "COLMAP + NeRF", "colmap_nerf_explicit_{label}"),
    (4, "COLMAP + 3DGS", "colmap_splat_explicit_{label}"),
    (5, "VGGT + NeRF", "vggt_nerf_explicit_{label}"),
    (6, "VGGT + 3DGS", "vggt_splat_explicit_{label}"),
    (7, "FSGR (appendix)", "fsgr_explicit_{label}"),
]


def find_json(metrics_dir: Path, prefix: str) -> Optional[Path]:
    # Prefer DreamSim-enriched sidecars when present.
    typed = sorted(
        metrics_dir.glob(f"{prefix}_*_with_dreamsim*.json"),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    # Prefer type-suffixed then legacy _with_dreamsim.json
    with_ds = [p for p in typed if "_with_dreamsim" in p.name and not p.name.endswith("_with_dreamsim.json")]
    legacy = [p for p in typed if p.name.endswith("_with_dreamsim.json")]
    if with_ds:
        return with_ds[0]
    if legacy:
        return legacy[0]
    matches = sorted(
        [p for p in metrics_dir.glob(f"{prefix}_*.json") if "_with_dreamsim" not in p.name],
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    return matches[0] if matches else None


def load_agg(path: Optional[Path]) -> Dict[str, Any]:
    if path is None or not path.is_file():
        return {}
    data = json.loads(path.read_text(encoding="utf-8"))
    return data.get("aggregate", data)


def num(agg: Dict[str, Any], key: str) -> Optional[float]:
    v = agg.get(key)
    if v is None:
        return None
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def fmt(v: Optional[float], digits: int = 3) -> str:
    if v is None:
        return "—"
    return f"{v:.{digits}f}"


def delta(a: Optional[float], b: Optional[float]) -> Optional[float]:
    if a is None or b is None:
        return None
    return b - a


def collect_pack(
    pack: Path,
    label: str,
    dreamsim_type: Optional[str],
) -> List[Dict[str, Any]]:
    metrics_dir = pack / "metrics_eval_locked_v2_explicit_split"
    rows: List[Dict[str, Any]] = []
    for row_num, method, tmpl in ROW_SPECS:
        prefix = tmpl.format(label=label)
        jpath = find_json(metrics_dir, prefix) if metrics_dir.is_dir() else None
        # If typed dreamsim requested, prefer matching sidecar
        if jpath and dreamsim_type and metrics_dir.is_dir():
            typed = sorted(
                metrics_dir.glob(f"{prefix}_*_with_dreamsim_{dreamsim_type}.json"),
                key=lambda p: p.stat().st_mtime,
                reverse=True,
            )
            if typed:
                jpath = typed[0]
        agg = load_agg(jpath)
        rows.append(
            {
                "row": row_num,
                "method": method,
                "prefix": prefix,
                "json": str(jpath) if jpath else "",
                "psnr": num(agg, "psnr"),
                "ssim": num(agg, "ssim"),
                "lpips": num(agg, "lpips"),
                "dreamsim": num(agg, "dreamsim"),
                "dreamsim_type": agg.get("dreamsim_type") or dreamsim_type or "",
                "dreamsim_version": agg.get("dreamsim_version") or "",
            }
        )
    return rows


def write_protocol_table(rows: List[Dict[str, Any]], title: str, out: Path) -> None:
    lines = [
        f"# {title}",
        "",
        "DreamSim type recorded per row when present (prefer `open_clip_vitb32` for WRIVA protocol).",
        "",
        "| Row | Method | PSNR ↑ | SSIM ↑ | LPIPS ↓ | DreamSim ↓ | DS type |",
        "|-----|--------|--------|--------|---------|------------|---------|",
    ]
    for r in rows:
        lines.append(
            f"| {r['row']} | {r['method']} | {fmt(r['psnr'], 2)} | {fmt(r['ssim'])} | "
            f"{fmt(r['lpips'])} | {fmt(r['dreamsim'])} | {r['dreamsim_type'] or '—'} |"
        )
    lines.append("")
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_delta_md(
    base: List[Dict[str, Any]],
    other: List[Dict[str, Any]],
    other_name: str,
    out: Path,
) -> None:
    lines = [
        f"# Delta: contiguous locked v2 vs {other_name}",
        "",
        "Δ = other − contiguous. For PSNR ↑ positive Δ is better; for DreamSim ↓ negative Δ is better.",
        "",
        "| Row | Method | PSNR cont | PSNR other | Δ PSNR | DreamSim cont | DreamSim other | Δ DreamSim |",
        "|-----|--------|-----------|------------|--------|---------------|----------------|------------|",
    ]
    for a, b in zip(base, other):
        d_psnr = delta(a["psnr"], b["psnr"])
        d_ds = delta(a["dreamsim"], b["dreamsim"])
        lines.append(
            f"| {a['row']} | {a['method']} | {fmt(a['psnr'], 2)} | {fmt(b['psnr'], 2)} | "
            f"{fmt(d_psnr, 2)} | {fmt(a['dreamsim'])} | {fmt(b['dreamsim'])} | {fmt(d_ds)} |"
        )
    lines.append("")
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_delta_csv(
    base: List[Dict[str, Any]],
    other: List[Dict[str, Any]],
    other_name: str,
    out: Path,
) -> None:
    fields = [
        "row",
        "method",
        "protocol_other",
        "psnr_contiguous",
        "psnr_other",
        "delta_psnr",
        "dreamsim_contiguous",
        "dreamsim_other",
        "delta_dreamsim",
        "json_contiguous",
        "json_other",
    ]
    with out.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for a, b in zip(base, other):
            w.writerow(
                {
                    "row": a["row"],
                    "method": a["method"],
                    "protocol_other": other_name,
                    "psnr_contiguous": a["psnr"],
                    "psnr_other": b["psnr"],
                    "delta_psnr": delta(a["psnr"], b["psnr"]),
                    "dreamsim_contiguous": a["dreamsim"],
                    "dreamsim_other": b["dreamsim"],
                    "delta_dreamsim": delta(a["dreamsim"], b["dreamsim"]),
                    "json_contiguous": a["json"],
                    "json_other": b["json"],
                }
            )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out-dir", type=Path, default=None)
    ap.add_argument("--dreamsim-type", type=str, default="open_clip_vitb32")
    ap.add_argument("--contiguous-pack", type=Path, default=None)
    ap.add_argument("--interleaved-pack", type=Path, default=None)
    ap.add_argument("--contiguous-label", type=str, default="100pct")
    ap.add_argument("--interleaved-label", type=str, default="interleaved")
    args = ap.parse_args()

    user = os.environ.get("USER") or getpass.getuser()
    base_exports = Path(f"/scratch/{user}/wriva/wriva_work_exports")
    cont_pack = args.contiguous_pack or (base_exports / "t02_v01_s00_input_locked_v2_100")
    int_pack = args.interleaved_pack or (base_exports / "t02_v01_s00_input_locked_v2_100_interleaved")
    out_dir = args.out_dir or (Path(__file__).resolve().parent.parent)
    out_dir.mkdir(parents=True, exist_ok=True)

    cont = collect_pack(cont_pack, args.contiguous_label, args.dreamsim_type)
    intl = collect_pack(int_pack, args.interleaved_label, args.dreamsim_type)

    write_protocol_table(cont, "Topology — contiguous (legacy / nested-style)", out_dir / "PAPER_TABLE_TOPOLOGY_CONTIGUOUS.md")
    write_protocol_table(intl, "Topology ablation — interleaved holdout", out_dir / "PAPER_TABLE_INTERLEAVED.md")

    # Keep legacy filenames but warn in markdown that this is NOT a capture-budget delta.
    write_delta_md(cont, intl, "topology_interleaved", out_dir / "PAPER_TABLE_DELTA_INTERLEAVED.md")
    write_delta_csv(cont, intl, "topology_interleaved", out_dir / "paper_table_delta_interleaved.csv")

    warn = out_dir / "PAPER_TABLE_DELTA_INTERLEAVED.md"
    if warn.is_file():
        body = warn.read_text(encoding="utf-8")
        banner = (
            "> **Not a capture-budget delta.** Contiguous vs interleaved score different "
            "test stems. Use `aggregate_nested_budget_tables.py` for nested 100/90/75.\n\n"
        )
        if "Not a capture-budget delta" not in body:
            warn.write_text(banner + body, encoding="utf-8")

    print(f"Wrote topology tables under {out_dir}")
    for name, rows in (
        ("contiguous", cont),
        ("topology_interleaved", intl),
    ):
        n_ok = sum(1 for r in rows if r["json"])
        print(f"  {name}: {n_ok}/7 rows with metrics JSON")


if __name__ == "__main__":
    main()
