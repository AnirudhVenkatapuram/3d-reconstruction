#!/usr/bin/env python3
"""
Prepare a VGGT-friendly image folder + manifest from a Nerfstudio transforms.json
(same images / scene as NeRF for fair comparison).

Upstream VGGT typically uses a list of image paths fed to ``load_and_preprocess_images``.
This script copies (or symlinks) ``images/*`` into a clean directory and writes:

  - image_list.txt   (paths relative to bundle root, one per line)
  - wriva_transforms_npz.npz  (optional): per-frame 4x4 c2w, intrinsics for diagnostics

Does not run VGGT — use the official repo with your VGGT conda env.
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import numpy as np

def _c2w_from_frame(fr: dict) -> np.ndarray:
    return np.array(fr["transform_matrix"], dtype=np.float64)


def _K_from_frame(fr: dict) -> np.ndarray:
    fx, fy = float(fr["fl_x"]), float(fr["fl_y"])
    cx, cy = float(fr["cx"]), float(fr["cy"])
    return np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1.0]], dtype=np.float64)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("pack_dir", type=Path, help="Directory with transforms.json and images/")
    ap.add_argument("-o", type=Path, required=True, help="Output bundle directory")
    ap.add_argument("--symlink", action="store_true", help="Symlink instead of copy images")
    ap.add_argument("--npz", action="store_true", help="Write wriva_transforms_npz.npz")
    args = ap.parse_args()

    pack = args.pack_dir.resolve()
    data = json.loads((pack / "transforms.json").read_text(encoding="utf-8"))
    frames = data["frames"]
    out = args.o.resolve()
    img_out = out / "images"
    img_out.mkdir(parents=True, exist_ok=True)

    rel_names = []
    c2ws = []
    Ks = []
    for fr in frames:
        name = Path(fr["file_path"]).name
        src = pack / "images" / name
        if not src.is_file():
            raise FileNotFoundError(src)
        dst = img_out / name
        if args.symlink:
            if dst.exists() or dst.is_symlink():
                dst.unlink()
            dst.symlink_to(src)
        else:
            shutil.copy2(src, dst)
        rel_names.append(f"images/{name}")
        c2ws.append(_c2w_from_frame(fr))
        Ks.append(_K_from_frame(fr))

    (out / "image_list.txt").write_text("\n".join(rel_names) + "\n", encoding="utf-8")
    meta = {
        "wriva_scene": data.get("wriva_scene", ""),
        "n_frames": len(frames),
        "source_pack": str(pack),
    }
    (out / "bundle_meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")

    if args.npz:
        np.savez(
            out / "wriva_transforms_npz.npz",
            c2w=np.stack(c2ws),
            K=np.stack(Ks),
        )

    print(f"Wrote {out} with {len(frames)} images; pass image paths to VGGT loader")


if __name__ == "__main__":
    main()
