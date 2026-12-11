#!/usr/bin/env python3
"""
Parallel-build stress variants from a WRIVA Nerfstudio pack using stress_subset.py.

Writes one output folder per variant under --out-root and a manifest.tsv.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import subprocess
import sys
from pathlib import Path


def _stress_subset_script() -> Path:
    root = Path(__file__).resolve().parents[3]  # .../nerf
    return root / "github" / "jhapl-nerf" / "scripts" / "wriva" / "stress_subset.py"


def run_subset(src: Path, dst: Path, fraction: float, seed: int) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    script = _stress_subset_script()
    if not script.is_file():
        raise FileNotFoundError(f"stress_subset.py not found at {script}")
    cmd = [
        sys.executable,
        str(script),
        str(src),
        "-o",
        str(dst),
        "--fraction",
        str(fraction),
        "--seed",
        str(seed),
    ]
    subprocess.run(cmd, check=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("pack_dir", type=Path, help="Nerfstudio pack with transforms.json")
    ap.add_argument("--out-root", type=Path, required=True)
    ap.add_argument("--fractions", type=float, nargs="+", default=[0.25, 0.5, 0.75, 1.0])
    ap.add_argument("-j", type=int, default=4, help="Parallel workers")
    args = ap.parse_args()

    root = args.out_root.resolve()
    root.mkdir(parents=True, exist_ok=True)
    rows = []
    jobs = []
    for frac in args.fractions:
        for seed in (0, 1, 2):
            name = f"f{frac}_s{seed}"
            dst = root / name
            jobs.append((frac, seed, dst))

    def _work(tup):
        frac, seed, dst = tup
        run_subset(args.pack_dir.resolve(), dst, frac, seed)
        return frac, seed, dst

    with concurrent.futures.ThreadPoolExecutor(max_workers=args.j) as ex:
        list(ex.map(_work, jobs))

    manifest = root / "manifest.tsv"
    lines = ["fraction\tseed\tpath\n"]
    for frac, seed, dst in jobs:
        lines.append(f"{frac}\t{seed}\t{dst}\n")
    manifest.write_text("".join(lines), encoding="utf-8")
    print(f"Wrote {manifest} ({len(jobs)} variants)")


if __name__ == "__main__":
    main()
