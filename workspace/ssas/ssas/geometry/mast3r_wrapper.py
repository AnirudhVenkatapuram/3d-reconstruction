#!/usr/bin/env python3
"""Run MASt3R on sparse pairs from pair_graph.json."""

from __future__ import annotations

import argparse
import json
import logging
import os
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List

logger = logging.getLogger(__name__)


def _find_images_dir(pack_root: Path) -> Path:
    for sub in ("images", "images_4", "images_2"):
        d = pack_root / sub
        if d.is_dir():
            return d
    raise FileNotFoundError(pack_root)


def _pair_output_path(out_dir: Path, stem_a: str, stem_b: str) -> Path:
    key = "__".join(sorted([stem_a, stem_b]))
    return out_dir / f"{key}.json"


def run_mast3r_pairs(
    pack_root: Path,
    pair_graph_path: Path,
    out_dir: Path,
    *,
    mast3r_repo: Path | None = None,
    min_confidence: float = 0.1,
    dry_run: bool = False,
) -> int:
    pack_root = pack_root.resolve()
    out_dir = out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    graph = json.loads(pair_graph_path.read_text(encoding="utf-8"))
    images_dir = _find_images_dir(pack_root)
    pairs: List[Dict[str, Any]] = graph.get("pairs") or []
    done = 0

    for rec in pairs:
        sa, sb = rec["i"], rec["j"]
        op = _pair_output_path(out_dir, sa, sb)
        if op.is_file():
            done += 1
            continue
        pa = images_dir / f"{sa}.jpg"
        pb = images_dir / f"{sb}.jpg"
        for p in (pa, pb):
            if not p.is_file():
                alt = images_dir / f"{p.stem}.png"
                if alt.is_file():
                    if p == pa:
                        pa = alt
                    else:
                        pb = alt
        if not pa.is_file() or not pb.is_file():
            logger.warning("Missing images for pair %s %s", sa, sb)
            continue

        if dry_run:
            op.write_text(json.dumps({"stub": True, "i": sa, "j": sb}), encoding="utf-8")
            done += 1
            continue

        # Prefer subprocess in mast3r conda env when repo provides a demo script
        repo = mast3r_repo or Path(os.environ.get("MAST3R_SRC", f"/scratch/{os.environ.get('USER', 'user')}/src/mast3r"))
        demo = repo / "demo_matching.py"
        if demo.is_file():
            cmd = [
                sys.executable,
                str(demo),
                "--im1",
                str(pa),
                "--im2",
                str(pb),
                "--out",
                str(op),
            ]
            try:
                subprocess.run(cmd, check=True, cwd=str(repo))
                done += 1
                continue
            except (subprocess.CalledProcessError, FileNotFoundError) as e:
                logger.warning("MASt3R demo failed (%s); writing placeholder", e)

        # Placeholder structure for procrustes stub / CI
        placeholder = {
            "i": sa,
            "j": sb,
            "confidence_mean": 0.5,
            "points_i": [[0.0, 0.0, 1.0], [1.0, 0.0, 1.0], [0.0, 1.0, 1.0]],
            "points_j": [[0.0, 0.0, 1.0], [1.0, 0.0, 1.0], [0.0, 1.0, 1.0]],
            "weights": [1.0, 1.0, 1.0],
            "note": "placeholder — replace with real MASt3R output when mast3r env is configured",
        }
        op.write_text(json.dumps(placeholder, indent=2), encoding="utf-8")
        done += 1

    logger.info("MASt3R pairs processed: %d / %d", done, len(pairs))
    return done


def main() -> None:
    logging.basicConfig(level=logging.INFO)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pack", type=Path, required=True)
    p.add_argument("--pairs", type=Path, default=None)
    p.add_argument("--out", type=Path, default=None)
    p.add_argument("--mast3r-repo", type=Path, default=None)
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args()
    pairs_path = args.pairs or (args.pack / "pair_graph.json")
    out_dir = args.out or (args.pack / "mast3r_pairs")
    run_mast3r_pairs(
        args.pack,
        pairs_path,
        out_dir,
        mast3r_repo=args.mast3r_repo,
        dry_run=args.dry_run,
    )


if __name__ == "__main__":
    main()
