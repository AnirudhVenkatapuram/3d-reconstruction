#!/usr/bin/env python3
"""Aggregate metrics JSON into wriva_benchmark_results.json."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List


def collect_metrics(pack_root: Path, track: str) -> Dict[str, Any]:
    pack_root = pack_root.resolve()
    metrics_dir = pack_root / "metrics_ssas"
    rows: List[Dict[str, Any]] = []
    if metrics_dir.is_dir():
        for mj in sorted(metrics_dir.glob("*.json")):
            data = json.loads(mj.read_text(encoding="utf-8"))
            rows.append({"file": mj.name, "aggregate": data.get("aggregate"), "split": data.get("split")})
    manifest = pack_root / "split_manifest_ssas.json"
    profile = None
    if manifest.is_file():
        profile = json.loads(manifest.read_text(encoding="utf-8")).get("profile")
    return {
        "pack": str(pack_root),
        "track": track,
        "split_profile": profile,
        "metrics_files": rows,
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pack", type=Path, required=True)
    p.add_argument("--track", type=str, default="cross_altitude")
    p.add_argument("--out", type=Path, default=None)
    args = p.parse_args()
    report = collect_metrics(args.pack, args.track)
    out = args.out or (args.pack / "wriva_benchmark_results.json")
    payload = {"version": "ssas_benchmark_v1", "reports": [report]}
    if out.is_file():
        existing = json.loads(out.read_text(encoding="utf-8"))
        existing.setdefault("reports", []).append(report)
        payload = existing
    out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
