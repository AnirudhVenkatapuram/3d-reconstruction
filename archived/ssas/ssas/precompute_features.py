"""CLI: precompute DINOv3 token features for a Nerfstudio pack."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import List

import torch
from PIL import Image
from tqdm import tqdm

from .feature_cache import FeatureCache
from .feature_extraction import extract_token_features

logger = logging.getLogger(__name__)
_IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


def _discover_images(pack_root: Path) -> List[Path]:
    pack_root = pack_root.resolve()
    for sub in ("images", "images_4", "images_2"):
        d = pack_root / sub
        if d.is_dir():
            paths = sorted(
                p for p in d.iterdir() if p.suffix.lower() in _IMAGE_EXTS
            )
            if paths:
                return paths
    raise FileNotFoundError(f"No images in {pack_root}")


def precompute_pack(
    pack_root: Path,
    out_dir: Path,
    *,
    model_name: str = "dinov3_vitb16",
    device: str = "cuda",
    image_size: int | None = None,
) -> FeatureCache:
    pack_root = pack_root.resolve()
    out_dir = out_dir.resolve()
    cache = FeatureCache(out_dir)
    dev = torch.device(device if torch.cuda.is_available() else "cpu")

    paths = _discover_images(pack_root)
    logger.info("Precomputing %d images -> %s", len(paths), out_dir)

    for img_path in tqdm(paths, desc="ssas-precompute"):
        stem = img_path.stem
        if stem in cache:
            continue
        im = Image.open(img_path).convert("RGB")
        if image_size:
            im = im.resize((image_size, image_size), Image.BILINEAR)
        chw = torch.from_numpy(
            __import__("numpy").array(im)
        ).permute(2, 0, 1).float() / 255.0
        feat = extract_token_features(chw, model_name=model_name, device=dev)
        cache.save(stem, feat)
    return cache


def main() -> None:
    logging.basicConfig(level=logging.INFO)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pack", type=Path, required=True)
    p.add_argument("--out", type=Path, default=None, help="Default: <pack>/ssas_cache")
    p.add_argument("--model", type=str, default="dinov3_vitb16")
    p.add_argument("--device", type=str, default="cuda")
    p.add_argument("--image-size", type=int, default=None)
    args = p.parse_args()
    out = args.out or (args.pack / "ssas_cache")
    cache = precompute_pack(
        args.pack, out, model_name=args.model, device=args.device, image_size=args.image_size
    )
    print(f"Wrote {len(cache)} entries to {out}")


if __name__ == "__main__":
    main()
