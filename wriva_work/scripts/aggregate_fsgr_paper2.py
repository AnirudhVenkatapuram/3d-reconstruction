#!/usr/bin/env python3
"""
Aggregate Paper 2 FSGR ablations vs Splatfacto baseline.

Protocols:
  train_incl   — scene reconstruction (val/test also in train); primary dense arm
  nested_100   — true-holdout dense (optional contrast)
  interleaved  — topology missing-view (NOT a capture budget)

  python wriva_work/scripts/aggregate_fsgr_paper2.py
"""
from __future__ import annotations

import argparse
import csv
import getpass
import json
import os
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


VARIANTS = [
    ("A0_splatfacto", "Splatfacto baseline", "splatfacto_explicit_{proto}"),
    ("A1_sal_l1", "Saliency-weighted L1 only", "fsgr_{proto}_A1_sal_l1"),
    ("A2_densify", "Saliency densification only", "fsgr_{proto}_A2_densify"),
    ("A3_perceptual", "VGGT perceptual only", "fsgr_{proto}_A3_perceptual"),
    ("A4_full", "Full FSGR", "fsgr_{proto}_A4_full"),
]

PROTO_PACKS = {
    "train_incl": "t02_v01_s00_input_nested_100_train_incl",
    "nested_100": "t02_v01_s00_input_nested_100",
    "interleaved": "t02_v01_s00_input_locked_v2_100_interleaved",
}

# Splatfacto baseline filename prefixes per protocol
SPLAT_LABEL_FALLBACK = {
    "train_incl": [
        "splatfacto_explicit_nested_100pct",
        "splatfacto_explicit_train_incl_test",
        "splatfacto_explicit_100pct",
    ],
    "nested_100": ["splatfacto_explicit_nested_100pct", "splatfacto_explicit_100pct"],
    "interleaved": ["splatfacto_explicit_interleaved", "splatfacto_explicit_90pct"],
}


def find_json(metrics_dir: Path, prefixes: List[str], dreamsim_type: str) -> Optional[Path]:
    for prefix in prefixes:
        typed = sorted(
            metrics_dir.glob(f"{prefix}_*_with_dreamsim*{dreamsim_type}*.json"),
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )
        if typed:
            return typed[0]
        plain = sorted(
            [p for p in metrics_dir.glob(f"{prefix}_*.json") if "_with_dreamsim" not in p.name],
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )
        if plain:
            return plain[0]
    # fuzzy: any json whose name contains the first prefix token
    return None


def load_agg(path: Optional[Path]) -> Dict[str, Any]:
    if path is None or not path.is_file():
        return {}
    data = json.loads(path.read_text(encoding="utf-8"))
    return data.get("aggregate", data)


def num(agg: Dict[str, Any], key: str) -> Optional[float]:
    v = agg.get(key)
    if v is None and key == "dreamsim":
        v = agg.get("dream_sim")
    try:
        return float(v) if v is not None else None
    except (TypeError, ValueError):
        return None


def fmt(v: Optional[float], d: int = 3) -> str:
    return "—" if v is None else f"{v:.{d}f}"


def prefixes_for(variant_id: str, proto: str, tmpl: str) -> List[str]:
    if variant_id == "A0_splatfacto":
        return SPLAT_LABEL_FALLBACK[proto]
    # train LABEL was fsgr_{proto}_{NAME} → metrics prefix = that label
    name = variant_id  # A1_sal_l1 etc.
    return [f"fsgr_{proto}_{name}", tmpl.format(proto=proto)]


def collect(exports: Path, dreamsim_type: str) -> Dict[str, List[Dict[str, Any]]]:
    out: Dict[str, List[Dict[str, Any]]] = {}
    for proto, pack_name in PROTO_PACKS.items():
        pack = exports / pack_name
        met = pack / "metrics_eval_locked_v2_explicit_split"
        rows: List[Dict[str, Any]] = []
        for vid, label, tmpl in VARIANTS:
            prefs = prefixes_for(vid, proto, tmpl)
            jpath = find_json(met, prefs, dreamsim_type) if met.is_dir() else None
            # also try glob for fsgr_*A*_
            if jpath is None and met.is_dir() and vid != "A0_splatfacto":
                cands = sorted(met.glob(f"*{vid}*"), key=lambda p: p.stat().st_mtime, reverse=True)
                cands = [p for p in cands if p.suffix == ".json" and "dreamsim" in p.name]
                if not cands:
                    cands = [p for p in sorted(met.glob(f"*{vid}*.json"), key=lambda p: p.stat().st_mtime, reverse=True) if "_with_dreamsim" not in p.name]
                jpath = cands[0] if cands else None
            agg = load_agg(jpath)
            rows.append(
                {
                    "variant": vid,
                    "method": label,
                    "psnr": num(agg, "psnr"),
                    "ssim": num(agg, "ssim"),
                    "lpips": num(agg, "lpips"),
                    "dreamsim": num(agg, "dreamsim"),
                    "dreamsim_std": num(agg, "dreamsim_std"),
                    "json": str(jpath) if jpath else "",
                }
            )
        out[proto] = rows
    return out


def write_md(rows: List[Dict[str, Any]], title: str, path: Path) -> None:
    lines = [
        f"# {title}",
        "",
        "Primary metric: **DreamSim** ↓ (`open_clip_vitb32`). Same WRIVA poses for all rows.",
        "",
        "| Variant | Method | PSNR ↑ | SSIM ↑ | LPIPS ↓ | DreamSim ↓ |",
        "|---------|--------|--------|--------|---------|------------|",
    ]
    for r in rows:
        ds = fmt(r["dreamsim"])
        if r.get("dreamsim_std") is not None:
            ds = f"{fmt(r['dreamsim'])} ± {fmt(r['dreamsim_std'])}"
        lines.append(
            f"| {r['variant']} | {r['method']} | {fmt(r['psnr'], 2)} | {fmt(r['ssim'])} | "
            f"{fmt(r['lpips'])} | {ds} |"
        )
    lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")


def write_csv(rows: List[Dict[str, Any]], path: Path) -> None:
    fields = ["variant", "method", "psnr", "ssim", "lpips", "dreamsim", "dreamsim_std", "json"]
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow({k: ("" if r.get(k) is None else r[k]) for k in fields})


def write_tradeoff(by_proto: Dict[str, List[Dict[str, Any]]], path: Path) -> None:
    dense_key = "train_incl" if by_proto.get("train_incl") else "nested_100"
    dense_label = "train_incl (reconstruction)" if dense_key == "train_incl" else "nested_100 (holdout)"
    lines = [
        f"# Paper 2 — dense ({dense_label}) vs interleaved tradeoff (DreamSim ↓)",
        "",
        "Δ = interleaved − dense (positive Δ means worse on missing-view topology).",
        "Do **not** interpret interleaved as a 90% capture budget.",
        "",
        f"| Variant | Method | DreamSim {dense_key} | DreamSim interleaved | Δ |",
        "|---------|--------|---------------------|----------------------|---|",
    ]
    nest = {r["variant"]: r for r in by_proto.get(dense_key, [])}
    intl = {r["variant"]: r for r in by_proto.get("interleaved", [])}
    for vid, _, _ in VARIANTS:
        a, b = nest.get(vid, {}), intl.get(vid, {})
        da, db = a.get("dreamsim"), b.get("dreamsim")
        delta = None if da is None or db is None else db - da
        lines.append(
            f"| {vid} | {a.get('method') or b.get('method') or vid} | {fmt(da)} | {fmt(db)} | {fmt(delta)} |"
        )
    lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dreamsim-type", default="open_clip_vitb32")
    ap.add_argument("--exports", type=Path, default=None)
    args = ap.parse_args()
    user = os.environ.get("USER") or getpass.getuser()
    exports = args.exports or Path(f"/scratch/{user}/wriva/wriva_work_exports")
    root = Path(__file__).resolve().parents[1]
    results = root.parent / "results"
    results.mkdir(parents=True, exist_ok=True)

    by_proto = collect(exports, args.dreamsim_type)
    for proto, rows in by_proto.items():
        write_md(rows, f"Paper 2 FSGR ablations — {proto}", root / f"PAPER2_TABLE_{proto.upper()}.md")
        write_csv(rows, results / f"paper2_fsgr_{proto}.csv")
        n_ok = sum(1 for r in rows if r["json"])
        print(f"  {proto}: {n_ok}/{len(rows)} variants with JSON")
    write_tradeoff(by_proto, root / "PAPER2_TRADEOFF_NESTED_VS_INTERLEAVED.md")
    print(f"Wrote Paper 2 tables under {root} and {results}")


if __name__ == "__main__":
    main()
