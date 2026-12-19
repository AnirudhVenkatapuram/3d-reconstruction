"""Tiny render-only CLI for standalone FSGR checkpoints.

Loads a saved param dict from ``train_standalone.train(...)`` and renders one
or more views into a directory.  GPU-only (uses gsplat).
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Optional, Sequence

import torch

from .data import StandaloneFrame, load_pack
from .train_standalone import _gsplat_render_fn

logger = logging.getLogger(__name__)


def _save_image(rgb: torch.Tensor, path: Path) -> None:
    from PIL import Image

    arr = (rgb.clamp(0, 1).detach().cpu().numpy() * 255.0).astype("uint8")
    Image.fromarray(arr).save(path)


def render_views(
    *,
    params_path: Path,
    pack_root: Path,
    output_dir: Path,
    split: str = "test",
    max_frames: int = 0,
) -> int:
    output_dir.mkdir(parents=True, exist_ok=True)
    params = torch.load(params_path, map_location="cpu")
    params = {k: torch.nn.Parameter(v) for k, v in params.items()}
    frames = load_pack(pack_root, split=split, max_frames=max_frames)
    n = 0
    for frame in frames:
        rendered = _gsplat_render_fn(params, frame)
        _save_image(rendered, output_dir / f"{frame.stem}.png")
        n += 1
    logger.info("standalone render: %d / %d frames -> %s", n, len(frames), output_dir)
    return n


def _build_argparser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="fsgr.standalone.render_standalone")
    p.add_argument("--params", type=Path, required=True)
    p.add_argument("--pack", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--split", type=str, default="test")
    p.add_argument("--max-frames", type=int, default=0)
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:  # pragma: no cover
    args = _build_argparser().parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    render_views(
        params_path=args.params,
        pack_root=args.pack,
        output_dir=args.output_dir,
        split=args.split,
        max_frames=args.max_frames,
    )
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())


__all__ = ["render_views", "main"]
