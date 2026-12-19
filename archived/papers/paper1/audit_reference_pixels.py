#!/usr/bin/env python3
"""Read GT halves of existing core evaluation composites; requires Pillow.

Writes only a JSON audit, never copies or changes image files.
"""
import hashlib
import json
from pathlib import Path
from PIL import Image

HERE = Path(__file__).resolve().parent
evidence = json.loads((HERE / "evidence_audit.json").read_text())
records = []
by_stem = {}
for run in evidence["runs"]:
    if run["protocol"] != "holdout":
        continue
    metric = json.loads(Path(run["source"]).read_text())
    folder = Path(metric["dreamsim_source"]["composite_dir"])
    for row in metric["per_image"]:
        path = folder / f"eval_img_{row['frame_index']:04d}.png"
        with Image.open(path) as composite:
            assert composite.width % 2 == 0, path
            reference = composite.crop((0, 0, composite.width // 2, composite.height))
            digest = hashlib.sha256(reference.tobytes()).hexdigest()
            size = list(reference.size)
        records.append({"budget": run["budget"], "method": run["method"],
                        "image_stem": row["image_stem"], "size": size,
                        "gt_pixel_sha256": digest, "composite_path": str(path)})
        by_stem.setdefault(row["image_stem"], set()).add((tuple(size), digest))
result = {"audit_date": "2026-10-19", "records_checked": len(records),
          "note": "Reference halves of existing composites. Equal target identities do not imply equal reference pixel grids.",
          "hash_definition": "SHA-256 of Pillow decoded reference-half bytes; size stored separately",
          "distinct_reference_variants_per_stem": {k: len(v) for k, v in by_stem.items()},
          "records": records}
(HERE / "pixel_grid_audit.json").write_text(json.dumps(result, indent=2) + "\n")
print(json.dumps({"records_checked": len(records),
                  "distinct_reference_variants_per_stem": result["distinct_reference_variants_per_stem"]}, indent=2))
