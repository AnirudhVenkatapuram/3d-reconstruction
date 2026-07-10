#!/usr/bin/env python3
"""
Aggregate the 7-row paper metrics table from locked v2 JSON artifacts.

Reads metrics_eval_locked_v2_explicit_split/*.json on the 100% pack and emits
Markdown + CSV suitable for Table 1 in the paper.

  python aggregate_paper_table.py
  python aggregate_paper_table.py --pack /scratch/USER/.../t02_v01_s00_input_locked_v2_100
"""
import argparse
import csv
import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


ROW_SPECS: List[Tuple[int, str, str, str, str]] = [
    # row, label, pose, renderer, json glob prefix
    (1, "WRIVA + NeRF", "WRIVA export", "Nerfacto", "nerfacto_explicit_100pct"),
    (2, "WRIVA + 3DGS", "WRIVA export", "Splatfacto", "splatfacto_explicit_100pct"),
    (3, "COLMAP + NeRF", "COLMAP SfM", "Nerfacto", "colmap_nerf_explicit_100pct"),
    (4, "COLMAP + 3DGS", "COLMAP SfM", "Splatfacto", "colmap_splat_explicit_100pct"),
    (5, "VGGT + NeRF", "VGGT feedforward", "Nerfacto", "vggt_nerf_explicit_100pct"),
    (6, "VGGT + 3DGS", "VGGT feedforward", "Splatfacto", "vggt_splat_explicit_100pct"),
    (7, "FSGR", "WRIVA + VGGT features", "FSGR", "fsgr_explicit_100pct"),
]

# Fallback job tags when multiple JSONs exist (prefer latest by mtime)
PREFERRED_TAGS = {
    "nerfacto_explicit_100pct": "11586729",
    "splatfacto_explicit_100pct": "11586729",
    "fsgr_explicit_100pct": "12807846",
}


def find_json(metrics_dir: Path, prefix: str) -> Optional[Path]:
    if prefix in PREFERRED_TAGS:
        p = metrics_dir / f"{prefix}_{PREFERRED_TAGS[prefix]}.json"
        if p.is_file():
            return p
    matches = sorted(metrics_dir.glob(f"{prefix}_*.json"), key=lambda p: p.stat().st_mtime, reverse=True)
    return matches[0] if matches else None


def load_aggregate(path: Path) -> Dict[str, Any]:
    data = json.loads(path.read_text(encoding="utf-8"))
    return data.get("aggregate", data)


def fmt_agg(agg: Dict[str, Any]) -> Tuple[str, str, str]:
    psnr = agg.get("psnr")
    ssim = agg.get("ssim")
    lpips = agg.get("lpips")
    if psnr is None:
        return "—", "—", "—"
    psnr_s = f"{psnr:.2f}"
    if agg.get("psnr_std") is not None:
        psnr_s += f" ± {agg['psnr_std']:.2f}"
    return psnr_s, f"{ssim:.3f}" if ssim is not None else "—", f"{lpips:.3f}" if lpips is not None else "—"


def build_table(metrics_dir: Path) -> List[Dict[str, str]]:
    rows: List[Dict[str, str]] = []
    for row_num, label, pose, renderer, prefix in ROW_SPECS:
        jpath = find_json(metrics_dir, prefix)
        entry: Dict[str, str] = {
            "row": str(row_num),
            "method": label,
            "pose_source": pose,
            "renderer": renderer,
            "psnr": "—",
            "ssim": "—",
            "lpips": "—",
            "json": "",
            "status": "missing",
        }
        if jpath:
            psnr, ssim, lpips = fmt_agg(load_aggregate(jpath))
            entry.update(psnr=psnr, ssim=ssim, lpips=lpips, json=str(jpath), status="ok")
        rows.append(entry)
    return rows


def write_markdown(rows: List[Dict[str, str]], out: Path) -> None:
    lines = [
        "# Paper Table 1 — 7-row factorial (100% training capture)",
        "",
        "Same 10 held-out test images (`image_000091`–`image_000100`) for every row.",
        "",
        "| Row | Method | Pose | Renderer | PSNR ↑ | SSIM ↑ | LPIPS ↓ | Status |",
        "|-----|--------|------|----------|--------|--------|---------|--------|",
    ]
    for r in rows:
        lines.append(
            f"| {r['row']} | {r['method']} | {r['pose_source']} | {r['renderer']} | "
            f"{r['psnr']} | {r['ssim']} | {r['lpips']} | {r['status']} |"
        )
    lines.append("")
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_csv(rows: List[Dict[str, str]], out: Path) -> None:
    fields = ["row", "method", "pose_source", "renderer", "psnr", "ssim", "lpips", "status", "json"]
    with out.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--pack", type=Path, default=None)
    ap.add_argument("--out-dir", type=Path, default=None)
    args = ap.parse_args()

    user = os.environ.get("USER") or os.environ.get("LOGNAME") or "user"
    pack = args.pack or Path(f"/scratch/{user}/wriva/wriva_work_exports/t02_v01_s00_input_locked_v2_100")
    metrics_dir = pack / "metrics_eval_locked_v2_explicit_split"
    out_dir = args.out_dir or (Path(__file__).resolve().parent.parent)
    out_dir.mkdir(parents=True, exist_ok=True)

    if not metrics_dir.is_dir():
        raise SystemExit(f"Missing metrics dir: {metrics_dir}")

    rows = build_table(metrics_dir)
    md_path = out_dir / "PAPER_TABLE_7ROW.md"
    csv_path = out_dir / "paper_table_7row.csv"
    write_markdown(rows, md_path)
    write_csv(rows, csv_path)

    print(f"Wrote {md_path}")
    print(f"Wrote {csv_path}")
    for r in rows:
        print(f"  row {r['row']}: {r['status']} — {r['method']}")


if __name__ == "__main__":
    main()
