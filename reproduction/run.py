#!/usr/bin/env python3
"""Verify the frozen camera packs or replay one published renderer fit."""
import argparse
import csv
import gzip
import hashlib
import json
from pathlib import Path, PurePosixPath
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parent
PACKS = ROOT / "packs"
MANIFEST = json.loads((PACKS / "manifest.json").read_text())
RENDERERS = MANIFEST["renderers"]
SPLITS = ("train", "val", "test")


def camera_pack(capture, arm):
    info = capture["arms"][arm]
    content = gzip.decompress((PACKS / info["file"]).read_bytes())
    if hashlib.sha256(content).hexdigest() != info["transforms_sha256"]:
        raise ValueError(f"Camera pack checksum mismatch for {info['file']}")
    transforms = json.loads(content)
    groups = {split: transforms[f"{split}_filenames"] for split in SPLITS}
    paths = [frame["file_path"] for frame in transforms["frames"]]
    if len(set(paths)) != len(paths):
        raise ValueError(f"Duplicate camera frames in {info['file']}")
    if info["counts"] != {split: len(names) for split, names in groups.items()}:
        raise ValueError(f"Incorrect camera counts in {info['file']}")
    if sum(map(len, groups.values())) != len(paths) or set(paths) != set().union(*groups.values()):
        raise ValueError(f"Camera splits must be disjoint and complete in {info['file']}")
    for name in paths:
        name_parts = PurePosixPath(name).parts
        if len(name_parts) != 2 or name_parts[0] != "images" or not name.endswith(".png"):
            raise ValueError(f"Expected images/<name>.png, received {name}")
        if name not in capture["images_sha256"]:
            raise ValueError(f"Missing frozen image hash for {name}")
    return content, transforms


def verify_images(capture, transforms, images):
    if not images.is_dir():
        raise ValueError(f"Expected a directory of canonical PNGs: {images}")
    for frame in transforms["frames"]:
        name = frame["file_path"]
        path = images / PurePosixPath(name).name
        if not path.is_file():
            raise ValueError(f"Missing canonical image {path}")
        with path.open("rb") as handle:
            digest = hashlib.file_digest(handle, "sha256").hexdigest()
        if digest != capture["images_sha256"][name]:
            raise ValueError(f"Canonical image differs from archived input: {path}")


def verify_packs():
    count = 0
    for capture in MANIFEST["captures"].values():
        _, full = camera_pack(capture, "C")
        reference = {f["file_path"]: f for f in full["frames"]}
        if set(reference) != set(capture["images_sha256"]):
            raise ValueError("Canonical RGB checksums do not match the full pool")
        _, retained = camera_pack(capture, "B")
        for arm in capture["arms"]:
            _, data = camera_pack(capture, arm)
            if data["paper1_normalization"] != full["paper1_normalization"]:
                raise ValueError("Normalization differs from the reference arm")
            for split in ("val", "test"):
                if data[f"{split}_filenames"] != full[f"{split}_filenames"]:
                    raise ValueError(f"{split} split differs from the reference arm")
            if arm == "A" and data["train_filenames"] != retained["train_filenames"]:
                raise ValueError("A and B have different retained views")
            if arm in ("D", "R1", "R2", "R3") and len(data["train_filenames"]) != len(retained["train_filenames"]):
                raise ValueError("The matched-count controls have the wrong number of images")
            for frame in data["frames"]:
                expected = reference[frame["file_path"]]
                if arm == "A" and frame["file_path"] in data["train_filenames"]:
                    # The pose replacement changes only training extrinsics.
                    frame = {**frame, "transform_matrix": expected["transform_matrix"]}
                if frame != expected:
                    raise ValueError(f"Frame differs outside the intervention: {frame['file_path']}")
            count += 1
    print(f"Verified {count} camera packs across {len(MANIFEST['captures'])} captures.")


def materialize(capture, arm, images, pack):
    if pack.exists() or pack.is_symlink():
        raise ValueError(f"Pack already exists: {pack}")
    content, transforms = camera_pack(capture, arm)
    verify_images(capture, transforms, images)
    pack.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(tempfile.mkdtemp(dir=pack.parent, prefix=".paper1-pack-"))
    try:
        (temporary / "transforms.json").write_bytes(content)
        (temporary / "images").symlink_to(images.resolve(), target_is_directory=True)
        temporary.rename(pack)
    finally:
        if temporary.exists():
            shutil.rmtree(temporary)
    print(f"Verified {len(transforms['frames'])} RGB checksums. Camera pack: {pack}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("list", help="List all published controlled-experiment cells as CSV")
    commands.add_parser("verify", help="Check published camera metadata, with no dataset or GPU")
    for name, help_text in (
        ("check-images", "Check every canonical PNG for one capture"),
        ("pack", "Create and verify a training pack"),
        ("fit", "Replay a published fit on verified canonical RGB"),
    ):
        command = commands.add_parser(name, help=help_text)
        command.add_argument("--capture", choices=MANIFEST["captures"], required=True)
        command.add_argument("--images", type=Path, required=True)
        if name in ("pack", "fit"):
            command.add_argument("--arm", required=True)
            command.add_argument("--pack", type=Path, required=True)
        if name == "fit":
            command.add_argument("--renderer", choices=RENDERERS, required=True)
            command.add_argument("--seed", type=int, required=True)
            command.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "list":
        writer = csv.writer(sys.stdout, lineterminator="\n")
        writer.writerow(("capture", "arm", "renderer", "seed"))
        for name, capture in MANIFEST["captures"].items():
            for arm in capture["arms"]:
                for renderer in RENDERERS:
                    for seed in capture["seeds"]:
                        writer.writerow((name, arm, renderer, seed))
        return
    if args.command == "verify":
        verify_packs()
        return
    capture = MANIFEST["captures"][args.capture]
    if args.command == "check-images":
        _, transforms = camera_pack(capture, "C")
        verify_images(capture, transforms, args.images)
        print(f"Verified all {len(transforms['frames'])} canonical PNGs for {args.capture}.")
        return
    if args.arm not in capture["arms"]:
        parser.error(f"{args.capture} arms: {', '.join(capture['arms'])}")
    if args.command == "fit":
        if args.seed not in capture["seeds"]:
            parser.error(f"{args.capture} seeds: {capture['seeds']}")
        if args.output.exists() or args.output.is_symlink():
            parser.error(f"Output already exists: {args.output}")
        if args.output.resolve() == args.pack.resolve() or args.output.resolve().is_relative_to(args.pack.resolve()):
            parser.error("Training output must be outside the camera pack")
        import torch
        if not torch.cuda.is_available() or torch.cuda.get_device_name() != MANIFEST["benchmark_gpu"]:
            parser.error(f"The published replay requires {MANIFEST['benchmark_gpu']}")
    materialize(capture, args.arm, args.images, args.pack)
    if args.command == "fit":
        subprocess.run([
            sys.executable, str(ROOT / "runner/paper1_v2_run.py"),
            "--pack", str(args.pack), "--output", str(args.output),
            "--renderer", args.renderer, "--track", "heldout",
            "--pose-source", "colmap" if args.arm == "A" else "wriva",
            "--seed", str(args.seed), "--iterations", str(MANIFEST["optimizer_steps"]), "--execute",
        ], check=True)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError) as exc:
        raise SystemExit(str(exc)) from exc
