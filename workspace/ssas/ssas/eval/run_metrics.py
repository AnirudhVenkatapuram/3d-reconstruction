#!/usr/bin/env python3
"""Per-image PSNR/SSIM/LPIPS for SSAS checkpoints (+ optional TTO)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

# Reuse wriva_work metrics runner when available
_WRIVA_METRICS = Path(__file__).resolve().parents[3] / "wriva_work" / "scripts" / "run_nerf_metrics.py"


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--load-config", type=Path, required=True)
    p.add_argument("--output-json", type=Path, required=True)
    p.add_argument("--split", choices=("test", "val"), default="test")
    p.add_argument("--tto-steps", type=int, default=0, help="If >0, run TTO before metrics (experimental)")
    p.add_argument("--output-csv", type=Path, default=None)
    p.add_argument("--render-dir", type=Path, default=None)
    p.add_argument("--top-k", type=int, default=10)
    args = p.parse_args()

    if args.tto_steps > 0:
        from .tto_latent import optimize_latent

        optimize_latent(args.load_config, steps=args.tto_steps)

    if _WRIVA_METRICS.is_file():
        argv = [
            str(_WRIVA_METRICS),
            "--load-config",
            str(args.load_config),
            "--output-json",
            str(args.output_json),
            "--split",
            args.split,
            "--top-k",
            str(args.top_k),
        ]
        if args.output_csv:
            argv += ["--output-csv", str(args.output_csv)]
        if args.render_dir:
            argv += ["--render-dir", str(args.render_dir)]
        import runpy

        sys.argv = argv
        runpy.run_path(str(_WRIVA_METRICS), run_name="__main__")
    else:
        out = {"note": "run_nerf_metrics.py not found", "config": str(args.load_config)}
        args.output_json.write_text(json.dumps(out, indent=2), encoding="utf-8")
        print(f"Wrote stub metrics to {args.output_json}")


if __name__ == "__main__":
    main()
