"""Independently trace the archived training cameras from both sparse models to renderer packs."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pycolmap

OUT = Path(__file__).resolve().parent
FLIP = np.diag([1, -1, -1])


def read(path):
    return json.loads(path.read_text())


def write(name, rows):
    with (OUT / name).open("w", newline="") as handle:
        writer = csv.DictWriter(handle, lineterminator="\n", fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def raw_poses(path):
    model = pycolmap.Reconstruction(str(path))
    result = {}
    for image in model.images.values():
        w2c = image.cam_from_world.matrix()
        rotation, offset = w2c[:, :3], w2c[:, 3]
        np.testing.assert_allclose(rotation @ rotation.T, np.eye(3), atol=1e-10)
        assert np.linalg.det(rotation) > .999999
        center = -rotation.T @ offset
        c2w = rotation.T @ FLIP
        np.testing.assert_allclose(rotation @ c2w, FLIP, atol=1e-10)
        np.testing.assert_allclose(rotation @ center + offset, 0, atol=1e-8)
        np.testing.assert_allclose(rotation @ (center - c2w[:, 2]) + offset, [0, 0, 1], atol=1e-8)
        result[Path(image.name).stem] = center, c2w
    return result


def rotation_degrees(a, b):
    trace = np.sum(a * b, axis=(-2, -1))
    return np.degrees(np.arccos(np.clip((trace - 1) / 2, -1, 1)))


def proper_rotation(matrix):
    u, _, vt = np.linalg.svd(matrix)
    return u @ np.diag([1., 1., np.linalg.det(u @ vt)]) @ vt


def pack(path, names):
    payload = read(path)
    frames = {frame["file_path"]: frame for frame in payload["frames"]}
    poses = np.stack([frames[name]["transform_matrix"] for name in names])
    return poses[:, :3, 3], poses[:, :3, :3], payload


def stats(row, prefix, values):
    for label, percentile in (("p10", 10), ("median", 50), ("p90", 90)):
        row[f"{prefix}_{label}"] = float(np.percentile(values, percentile))


def overlay(ax, ref, est, rr, er):
    centered = ref - ref.mean(0)
    _, _, vt = np.linalg.svd(centered, full_matrices=False)
    basis = vt[:2].T
    unit = 0.08 * np.linalg.norm(np.ptp(centered @ basis, axis=0))
    x = (ref - ref.mean(0)) @ basis
    y = (est - ref.mean(0)) @ basis
    ax.scatter(*x.T, color="#315a97", s=5, alpha=0.35)
    ax.scatter(*y.T, color="#b25137", s=5, alpha=0.35)
    ids = np.unique(np.linspace(0, len(x)-1, 15, dtype=int))
    for pos, rots, color in ((x, rr, "#315a97"), (y, er, "#b25137")):
        for i in ids:
            forward, right = -rots[i, :, 2], rots[i, :, 0]
            rays = unit * np.stack((forward - right * 0.4, forward + right * 0.4)) @ basis
            triangle = np.vstack((pos[i], pos[i] + rays, pos[i]))
            ax.plot(*triangle.T, color=color, alpha=0.74, lw=0.7)
    ax.set_aspect("equal", adjustable="datalim")
    ax.set_xlabel("Reference center PC1")
    ax.set_ylabel("Reference center PC2")


def main(replication, screen, t04):
    plt.rcParams.update({"pdf.fonttype": 42, "font.size": 9})
    fig, axes = plt.subplots(2, 3, figsize=(9.3, 5.6), layout="constrained")
    manifest = read(replication / "manifest.json")
    summaries, points = [], []
    for column, scene in enumerate(manifest["scenes"]):
        sid = scene["scene"]
        names = sorted(scene["retained"])
        cell = screen / f"new_scanning_{sid}"
        source = read(cell / "screen.json")
        ref = raw_poses(Path(source["source_archive_scene"]) / "our_gt_to_user")
        models = [p for p in (cell / "sparse").iterdir() if p.is_dir()]
        model = max(models, key=lambda p: pycolmap.Reconstruction(str(p)).num_reg_images())
        est = raw_poses(model)
        ref_path = Path(scene["arms"]["B"]["pack"]) / "transforms.json"
        est_path = Path(scene["arms"]["A"]["pack"]) / "transforms.json"
        rc, rr, reference = pack(ref_path, names)
        ec, er, estimated = pack(est_path, names)
        for raw_path, arm in ((ref_path, "B"), (est_path, "A")):
            assert hashlib.sha256(raw_path.read_bytes()).hexdigest() == scene["arms"][arm]["transforms_sha256"]
        nrm = reference["paper1_normalization"]
        norm = nrm["scale"]
        full_arm = scene["arms"]["C"]
        full_path = Path(full_arm["pack"]) / "transforms.json"
        assert hashlib.sha256(full_path.read_bytes()).hexdigest() == full_arm["transforms_sha256"]
        canonical = read(full_path)
        assert canonical["paper1_normalization"] == nrm
        for frame in canonical["frames"]:
            center, rotation = ref[Path(frame["file_path"]).stem]
            transform = np.asarray(frame["transform_matrix"])
            np.testing.assert_allclose(transform[:3, 3], (center - nrm["center"]) * norm, atol=1e-9)
            np.testing.assert_allclose(transform[:3, :3], rotation, atol=1e-9)
        ref_c, ref_r = zip(*(ref[Path(n).stem] for n in names))
        src_c, src_r = map(np.stack, zip(*(est[Path(n).stem] for n in names)))
        np.testing.assert_allclose((np.asarray(ref_c) - nrm["center"]) * norm, rc, atol=1e-9)
        np.testing.assert_allclose(ref_r, rr, atol=1e-9)
        align = scene["estimated_alignment"]
        assert set(align["alignment_training_ids"]) == set(names)
        global_r = np.asarray(align["rotation"])
        assert np.linalg.det(global_r) > .999999 and align["scale"] > 0
        np.testing.assert_allclose(align["scale"] * src_c @ global_r.T + align["translation"], ec, atol=1e-9)
        np.testing.assert_allclose(global_r @ src_r, er, atol=1e-9)
        b_frames = {frame["file_path"]: frame for frame in reference["frames"]}
        for frame in estimated["frames"]:
            if frame["file_path"] not in names:
                assert frame == b_frames[frame["file_path"]]
        archived_pos = np.linalg.norm(ec - rc, axis=1) / norm
        archived_rot = rotation_degrees(er, rr)

        # Orientation-only proper global rotation. Fit positive scale and translation to centers
        # with that rotation fixed. This is a sensitivity diagnostic, not a trained alternative.
        orient = proper_rotation(np.sum(rr @ src_r.transpose(0, 2, 1), axis=0))
        alt_r = orient @ src_r
        x = (src_c - src_c.mean(0)) @ orient.T
        y = rc - rc.mean(0)
        alt_scale = float(np.sum(x * y) / np.sum(x * x))
        alt_rot = rotation_degrees(alt_r, rr)
        alt_pos = np.linalg.norm(alt_scale * x - y, axis=1) / norm
        successive_est = src_r[:-1].transpose(0, 2, 1) @ src_r[1:]
        successive_ref = rr[:-1].transpose(0, 2, 1) @ rr[1:]
        relative = rotation_degrees(successive_est, successive_ref)

        row = dict(capture=sid, n=len(names), alternate_center_scale=alt_scale)
        stats(row, "archived_position", archived_pos)
        stats(row, "archived_rotation_deg", archived_rot)
        stats(row, "orientation_fit_position", alt_pos)
        stats(row, "orientation_fit_rotation_deg", alt_rot)
        stats(row, "adjacent_relative_deg", relative)
        summaries.append(row)
        for name, p, a, p2, a2 in zip(names, archived_pos, archived_rot, alt_pos, alt_rot):
            points.append(dict(capture=sid, frame=Path(name).stem, archived_position=p, archived_rotation_deg=a,
                               orientation_fit_position=p2, orientation_fit_rotation_deg=a2))
        overlay(axes[0, column], rc, ec, rr, er)
        axes[0, column].set_title(f"Princeton365 {sid}")
        ax = axes[1, column]
        for angles, color, label in ((archived_rot, "#b25137", "Archived center fit"),
                                     (alt_rot, "#315a97", "Orientation fit")):
            ax.step(np.sort(angles), np.arange(1, len(angles) + 1)/len(angles), where="post", color=color, label=label)
        ax.set(xlim=(0, 180), ylim=(0, 1.04), xlabel="Training rotation disagreement (°)")
        if column == 0:
            ax.set_ylabel("Fraction of cameras")
    axes[1, 0].legend(frameon=False, fontsize=8, loc="lower right")
    fig.savefig(OUT.parent / "figures/pose_audit.pdf")
    fig.savefig(OUT.parent / "figures/pose_audit.png", dpi=175)

    a = read(t04 / "pack_A/transforms.json")
    names = sorted(a["train_filenames"])
    ac, ar, _ = pack(t04 / "pack_A/transforms.json", names)
    bc, br, _ = pack(t04 / "pack_B/transforms.json", names)
    row = dict(capture="t04", n=len(names), alternate_center_scale="")
    stats(row, "archived_position", np.linalg.norm(ac - bc, axis=1) / a["paper1_normalization"]["scale"])
    stats(row, "archived_rotation_deg", rotation_degrees(ar, br))
    assert len(names) == 44
    summaries.append(row)
    write("pose_disagreement.csv", summaries)
    write("princeton_pose_disagreement_per_camera.csv", points)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("replication", "screen", "t04"):
        parser.add_argument(arg, type=Path)
    args = parser.parse_args()
    main(args.replication, args.screen, args.t04)
