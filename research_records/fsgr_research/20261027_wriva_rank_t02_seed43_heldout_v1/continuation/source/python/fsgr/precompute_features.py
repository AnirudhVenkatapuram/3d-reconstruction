"""CLI: precompute VGGT GuideFeatures for every image in a Nerfstudio pack.

Usage::

    python -m fsgr.precompute_features \
        --pack /scratch/$USER/wriva/wriva_work_exports/t02_v01_s00_input_locked_v2_100 \
        --out  /scratch/$USER/wriva/wriva_work_exports/t02_v01_s00_input_locked_v2_100/fsgr_cache \
        --vggt-checkpoint facebook/VGGT-1B

This module is import-time safe (no torch / VGGT imports until ``main`` runs)
and accepts a ``vggt_factory`` callable so unit tests can plug in a tiny fake
VGGT and still exercise the manifest / IO logic on CPU.
"""

from __future__ import annotations

import argparse
import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable, List, Optional, Sequence, Tuple

import numpy as np

logger = logging.getLogger(__name__)

_IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


@dataclass
class _PackImages:
    pack_root: Path
    images_dir: Path
    image_paths: List[Path]


def _discover_pack_images(pack_root: Path) -> _PackImages:
    """Find the ``images/`` directory in a pack.  Falls back to images_2 / images_4."""
    pack_root = pack_root.resolve()
    for sub in ("images", "images_2", "images_4", "images_8"):
        candidate = pack_root / sub
        if candidate.is_dir():
            paths = sorted(p for p in candidate.iterdir() if p.suffix.lower() in _IMAGE_EXTS)
            if paths:
                return _PackImages(pack_root=pack_root, images_dir=candidate, image_paths=paths)
    raise FileNotFoundError(f"no images directory with images found under {pack_root}")


def _filter_train_only(pack: _PackImages) -> List[Path]:
    """Keep only frames that appear in ``train_filenames`` of ``transforms.json`` (if present).

    Falls back to all images if the file lacks the explicit split.
    """
    transforms_path = pack.pack_root / "transforms.json"
    if not transforms_path.is_file():
        return pack.image_paths
    try:
        with transforms_path.open() as f:
            data = json.load(f)
    except json.JSONDecodeError:
        return pack.image_paths
    train = data.get("train_filenames")
    if not train:
        return pack.image_paths
    train_stems = {Path(p).stem for p in train}
    return [p for p in pack.image_paths if p.stem in train_stems]


def _load_image_chw(path: Path, target_size: int) -> "np.ndarray":
    from PIL import Image

    im = Image.open(path).convert("RGB")
    if target_size > 0 and (im.size[0] != target_size or im.size[1] != target_size):
        im = im.resize((target_size, target_size), Image.LANCZOS)
    arr = np.asarray(im, dtype=np.float32) / 255.0
    return arr.transpose(2, 0, 1)  # (3, H, W)


def _build_argparser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="fsgr.precompute_features")
    p.add_argument("--pack", type=Path, required=True, help="Nerfstudio pack root (contains images/ + transforms.json)")
    p.add_argument("--out", type=Path, default=None, help="Cache root; default <pack>/fsgr_cache")
    p.add_argument("--vggt-checkpoint", type=str, default="facebook/VGGT-1B")
    p.add_argument("--vggt-path", type=str, default=None, help="Path to VGGT repo to add to sys.path")
    p.add_argument("--image-size", type=int, default=518, help="VGGT input size (must be divisible by patch size)")
    p.add_argument("--patch-size", type=int, default=14)
    p.add_argument("--semantic-layer", type=int, default=-1)
    p.add_argument("--structural-layer", type=int, default=0)
    p.add_argument("--saliency-kind", choices=["activation", "saliency_rank", "feature_contrast", "rgb_edges"], default="activation")
    p.add_argument("--device", type=str, default="cuda")
    p.add_argument("--max-images", type=int, default=0, help="Process at most N images (0 = all)")
    p.add_argument("--all-frames", action="store_true", help="Process every image, not just train_filenames")
    p.add_argument("--overwrite", action="store_true", help="Re-extract even if cache entry already exists")
    return p


def _default_vggt_factory(args: argparse.Namespace) -> Tuple[Callable, Callable]:
    """Returns ``(vggt_module, aggregate_fn)`` using the real VGGT."""
    import torch

    from .vggt_backbone import load_frozen_vggt, vggt_aggregate

    device = torch.device(args.device if torch.cuda.is_available() and args.device.startswith("cuda") else "cpu")
    model = load_frozen_vggt(
        args.vggt_checkpoint,
        device=device,
        vggt_path=args.vggt_path,
        img_size=args.image_size,
        patch_size=args.patch_size,
    )
    # Offline extraction uses layer zero for structural features and all
    # layers for its attention proxy. Recent VGGT checkouts retain only a
    # sparse set by default; retain every layer without renumbering them.
    aggregator = getattr(model, "aggregator", None)
    if aggregator is not None and hasattr(aggregator, "cached_layer_indices"):
        aggregator.cached_layer_indices = set(range(aggregator.depth))
    return model, vggt_aggregate


def main(
    argv: Optional[Sequence[str]] = None,
    vggt_factory: Optional[Callable[[argparse.Namespace], Tuple[object, Callable]]] = None,
) -> int:
    """Entry point.

    ``vggt_factory(args) -> (vggt_module, aggregate_fn)`` is injectable for tests:

        * ``vggt_module`` -- any object with ``.eval()`` / can be passed to ``aggregate_fn``.
        * ``aggregate_fn(model, images_BS3HW) -> (tokens_list, patch_start_idx)``.
    """
    args = _build_argparser().parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    pack = _discover_pack_images(args.pack)
    image_paths = pack.image_paths if args.all_frames else _filter_train_only(pack)
    if args.max_images > 0:
        image_paths = image_paths[: args.max_images]
    logger.info("FSGR precompute: %d images from %s", len(image_paths), pack.images_dir)

    out_dir = args.out if args.out is not None else (pack.pack_root / "fsgr_cache")

    # Imports deferred so the CLI module is importable on CPU CI.
    import torch

    from .feature_cache import FeatureCache
    from .feature_extraction import extract_guide_features

    cache = FeatureCache(out_dir)

    factory = vggt_factory if vggt_factory is not None else _default_vggt_factory
    vggt_model, aggregate_fn = factory(args)

    # Move VGGT inputs to the same device as the loaded model (GPU on Rivanna,
    # CPU under pytest with the FakeVGGT factory).
    try:
        model_device = next(iter(vggt_model.parameters())).device  # type: ignore[arg-type]
    except (StopIteration, AttributeError):
        model_device = torch.device("cpu")
    logger.info("FSGR precompute: VGGT on %s", model_device)

    n_done = 0
    failures = []
    for img_path in image_paths:
        stem = img_path.stem
        if stem in cache and not args.overwrite:
            continue
        chw = _load_image_chw(img_path, args.image_size)
        x = torch.from_numpy(chw).unsqueeze(0).unsqueeze(0).to(model_device)  # (1, 1, 3, H, W)
        try:
            with torch.no_grad():
                tokens_list, patch_start_idx = aggregate_fn(vggt_model, x)
        except Exception as exc:
            logger.error("VGGT forward failed for %s: %s", img_path, exc)
            failures.append(str(img_path))
            continue
        guides = extract_guide_features(
            tokens_list=list(tokens_list),
            patch_start_idx=int(patch_start_idx),
            image_h=x.shape[-2],
            image_w=x.shape[-1],
            semantic_layer=args.semantic_layer,
            structural_layer=args.structural_layer,
            patch_size=args.patch_size,
        )
        guide = guides[0][0]
        if args.saliency_kind != "activation":
            from .research.guide_maps import derive_map
            # Match the original two-stage experiment's fp16 feature-cache
            # round trip exactly when generating a transformed guide directly.
            guide.saliency = derive_map(args.saliency_kind, guide.semantic.half().float(),
                torch.from_numpy(chw), (args.image_size, args.image_size))
        cache.save(
            stem=stem,
            guide=guide,
            image_h=x.shape[-2],
            image_w=x.shape[-1],
            patch_size=args.patch_size,
        )
        n_done += 1
        if n_done % 25 == 0:
            logger.info("FSGR precompute: %d / %d", n_done, len(image_paths))

    logger.info("FSGR precompute done: %d / %d cached -> %s", n_done, len(image_paths), out_dir)
    if failures:
        raise RuntimeError(f"Incomplete guide cache: {len(failures)} failed images: {failures}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())


__all__ = ["main"]
