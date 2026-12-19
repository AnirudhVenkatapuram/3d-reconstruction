"""Map fixed reference queries into the trained A checkpoint's world frame."""
import argparse
import json
from pathlib import Path

import numpy as np

from run import MANIFEST, camera_pack, verify_images


def remap(name, images, output):
    capture = MANIFEST["captures"][name]
    _, a = camera_pack(capture, "A")
    _, b = camera_pack(capture, "B")
    if a["train_filenames"] != b["train_filenames"] or a["test_filenames"] != b["test_filenames"]:
        raise ValueError("A and B must share training and evaluation identities")
    verify_images(capture, a, images)
    aa, bb = [{f["file_path"]: np.asarray(f["transform_matrix"]) for f in pack["frames"]} for pack in (a, b)]
    train = a["train_filenames"]
    estimated, reference = [np.stack([poses[n] for n in train]) for poses in (aa, bb)]
    rot_a, rot_b = estimated[:, :3, :3], reference[:, :3, :3]
    u, _, vt = np.linalg.svd(np.sum(rot_b @ rot_a.transpose(0, 2, 1), axis=0))
    rotation = u @ np.diag([1., 1., np.linalg.det(u @ vt)]) @ vt
    center_a, center_b = estimated[:, :3, 3], reference[:, :3, 3]
    x = (center_a - center_a.mean(0)) @ rotation.T
    y = center_b - center_b.mean(0)
    scale = float(np.sum(x * y) / np.sum(x * x))
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("Orientation fit has no positive center scale")
    shift = center_b.mean(0) - scale * rotation @ center_a.mean(0)
    query_names = set(a["test_filenames"])
    for frame in a["frames"]:
        key = frame["file_path"]
        if key not in query_names:
            continue
        original = bb[key]
        np.testing.assert_array_equal(original, aa[key])
        pose = original.copy()
        pose[:3, :3] = rotation.T @ original[:3, :3]
        pose[:3, 3] = rotation.T @ (original[:3, 3] - shift) / scale
        np.testing.assert_allclose(rotation @ pose[:3, :3], original[:3, :3], atol=1e-10)
        np.testing.assert_allclose(scale * rotation @ pose[:3, 3] + shift, original[:3, 3], atol=1e-10)
        frame["transform_matrix"] = pose.tolist()
    alignment = dict(capture=name, scale=scale, rotation=rotation.tolist(), translation=shift.tolist(),
                     training_identifiers=train, test_identifiers=sorted(query_names))
    output.mkdir(parents=True)
    (output / "transforms.json").write_text(json.dumps(a, indent=2) + "\n")
    (output / "images").symlink_to(images.resolve(), target_is_directory=True)
    (output / "alignment.json").write_text(json.dumps(alignment, indent=2) + "\n")
    print(f"Mapped {len(query_names)} queries using {len(train)} retained training camera pairs: {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capture", choices=[x for x in MANIFEST["captures"] if x.startswith("princeton365-")], required=True)
    parser.add_argument("--images", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    remap(args.capture, args.images, args.output)
