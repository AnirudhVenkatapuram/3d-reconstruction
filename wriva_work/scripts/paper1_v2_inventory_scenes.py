#!/usr/bin/env python3
"""Inventory recoverable WRIVA exports without reading credentials/download tokens."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
from paper1_v2_build_spatial_splits import center, digest, geometry, write_json


def inventory(root: Path) -> dict:
    rows = []
    for p in sorted((root / "wriva_work_exports").glob("*/transforms.json")):
        d = json.loads(p.read_text())
        fs = d.get("frames", [])
        if not fs:
            continue
        missing = [f["file_path"] for f in fs if not (p.parent / f["file_path"]).is_file()]
        rows.append({"pack": str(p.parent), "transforms_sha256": digest(p), "capture_tag": d.get("wriva_scene"),
                     "frame_count": len(fs), "rgb_available": len(fs) - len(missing), "missing_rgb_count": len(missing),
                     "origin_lat_lon_alt": d.get("wriva_origin_lat_lon_alt"),
                     "axis_spans_m": [max(center(f)[a] for f in fs) - min(center(f)[a] for f in fs) for a in range(3)],
                     "source": "surviving WRIVA export, not raw reference/input challenge bundle"})
    historic = ["camera-models", "image-density", "image-resolution", "reconstructed-area", "varying-altitudes", "ptz-detection", "artifact-injection"]
    return {"checked_utc_date": "2026-10-19", "wriva_root": str(root), "resolved_root": str(root.resolve()),
            "exports": rows, "capture_tags": sorted({r["capture_tag"] for r in rows if r["capture_tag"]}),
            "surviving_site_codes": ["A01"],
            "independent_site_count_established": 1,
            "historical_raw_categories": {n: {"path": str(root / "tier1" / n), "exists": (root / "tier1" / n).exists()} for n in historic},
            "historical_sources": ["/home/qzf7nj/nerf/PROGRESS_STATUS.md:5-16", "ssas/README.md:16-17"],
            "limitations": ["Two surviving captures of JHU/APL A01 must not be called independent scenes.",
                            "No original reference images/metadata survive in current tier1; input-only export frames are available.",
                            "No original WRIVA archives were found within bounded searches of /scratch/qzf7nj (depth8) or home (depth6)."],
            "restore": {"landing": "https://ieee-dataport.org/open-access/wriva-public-data",
                        "public_catalog_checked": "2026-10-19", "anonymous_landing_status": 200, "anonymous_archive_head_status": 403,
                        "access": "Landing states open-access files require logged-in free IEEE account; authenticated download URL needed.",
                        "recommended_archive": "wriva-challenge-datasets-varying-altitudes-1.zip", "catalog_size_gb": 27.62,
                        "candidate_independent_site_codes": ["A05", "A06", "A08", "M07"],
                        "candidate_vectors_to_inspect": ["t04_v05", "t04_v10"],
                        "reference_site_mapping": "Official landing: A01 JHU-APL; A05/A06/A08 MUTC; M07 MATF1",
                        "candidate_vector_source": "https://arxiv.org/html/2608.29211v1#S4.T1"}}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--wriva-root", type=Path, default=Path("/scratch/qzf7nj/wriva"))
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    result = inventory(a.wriva_root)
    write_json(a.output, result)
    print(json.dumps({"capture_tags": result["capture_tags"], "export_count": len(result["exports"]), "site_count": result["independent_site_count_established"]}, indent=2))


if __name__ == "__main__":
    main()
