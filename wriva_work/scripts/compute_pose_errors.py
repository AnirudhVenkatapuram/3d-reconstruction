#!/usr/bin/env python3
"""
Compare camera poses on a nested_100 pack:

  - WRIVA pack transforms.json (reference)
  - pose_exports/colmap_<label>/transforms.json
  - pose_exports/vggt_<label>/transforms.json

Reports median/mean translation (m) and rotation (deg) after a Sim(3)
Umeyama alignment of camera centers (COLMAP/VGGT live in different frames/scales).

  python compute_pose_errors.py
  python compute_pose_errors.py --pack /scratch/$USER/wriva/wriva_work_exports/t02_v01_s00_input_nested_100 \\
      --label nested_100pct
"""
from __future__ import annotations

import argparse
import csv
import getpass
import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np


def _stem(file_path: str) -> str:
    return Path(file_path).stem


def load_c2w_by_stem(path: Path) -> Dict[str, np.ndarray]:
    data = json.loads(path.read_text(encoding="utf-8"))
    out: Dict[str, np.ndarray] = {}
    for fr in data.get("frames") or []:
        fp = fr.get("file_path")
        tm = fr.get("transform_matrix")
        if not fp or tm is None:
            continue
        c2w = np.asarray(tm, dtype=np.float64)
        if c2w.shape != (4, 4):
            c2w = c2w.reshape(4, 4)
        out[_stem(str(fp))] = c2w
    return out


def umeyama_similarity(
    src: np.ndarray, dst: np.ndarray
) -> Tuple[float, np.ndarray, np.ndarray]:
    """
    Similarity transform mapping src -> dst: dst ≈ s * R @ src + t
    (column vectors; src/dst are Nx3). Returns (s, R, t).
    """
    assert src.shape == dst.shape and src.shape[1] == 3
    n = src.shape[0]
    if n < 3:
        raise ValueError(f"Need ≥3 points for Umeyama, got {n}")
    mu_s = src.mean(axis=0)
    mu_d = dst.mean(axis=0)
    src_c = src - mu_s
    dst_c = dst - mu_d
    var_s = float((src_c**2).sum() / n)
    cov = (dst_c.T @ src_c) / n
    u, d, vt = np.linalg.svd(cov)
    s_fix = np.eye(3)
    if np.linalg.det(u) * np.linalg.det(vt) < 0:
        s_fix[2, 2] = -1
    r = u @ s_fix @ vt
    scale = float(np.trace(np.diag(d) @ s_fix) / (var_s + 1e-12))
    t = mu_d - scale * r @ mu_s
    return scale, r, t


def apply_sim3_to_c2w(c2w: np.ndarray, s: float, r: np.ndarray, t: np.ndarray) -> np.ndarray:
    """Align estimated c2w into reference frame via Sim(3) on camera pose."""
    out = np.eye(4, dtype=np.float64)
    out[:3, :3] = r @ c2w[:3, :3]
    out[:3, 3] = s * (r @ c2w[:3, 3]) + t
    return out


def rotation_angle_deg(r_a: np.ndarray, r_b: np.ndarray) -> float:
    """Geodesic angle between two rotation matrices (degrees)."""
    r_err = r_a @ r_b.T
    cos_theta = (np.trace(r_err) - 1.0) * 0.5
    cos_theta = float(np.clip(cos_theta, -1.0, 1.0))
    return float(np.degrees(np.arccos(cos_theta)))


def evaluate_pair(
    ref: Dict[str, np.ndarray], est: Dict[str, np.ndarray], name: str
) -> Dict[str, Any]:
    common = sorted(set(ref) & set(est))
    result: Dict[str, Any] = {
        "pose_source": name,
        "n_ref": len(ref),
        "n_est": len(est),
        "n_paired": len(common),
        "n_ref_only": len(set(ref) - set(est)),
        "n_est_only": len(set(est) - set(ref)),
        "scale": None,
        "trans_median_m": None,
        "trans_mean_m": None,
        "rot_median_deg": None,
        "rot_mean_deg": None,
        "per_frame": [],
    }
    if len(common) < 3:
        return result

    src = np.stack([est[s][:3, 3] for s in common], axis=0)
    dst = np.stack([ref[s][:3, 3] for s in common], axis=0)
    scale, r_align, t_align = umeyama_similarity(src, dst)
    result["scale"] = float(scale)

    trans_errs: List[float] = []
    rot_errs: List[float] = []
    for stem in common:
        aligned = apply_sim3_to_c2w(est[stem], scale, r_align, t_align)
        te = float(np.linalg.norm(ref[stem][:3, 3] - aligned[:3, 3]))
        re = rotation_angle_deg(ref[stem][:3, :3], aligned[:3, :3])
        trans_errs.append(te)
        rot_errs.append(re)
        result["per_frame"].append(
            {
                "image_stem": stem,
                "pose_source": name,
                "trans_err_m": te,
                "rot_err_deg": re,
            }
        )

    result["trans_median_m"] = float(np.median(trans_errs))
    result["trans_mean_m"] = float(np.mean(trans_errs))
    result["rot_median_deg"] = float(np.median(rot_errs))
    result["rot_mean_deg"] = float(np.mean(rot_errs))
    return result


def write_markdown(results: List[Dict[str, Any]], pack: Path, label: str, out: Path) -> None:
    lines = [
        "# Pose errors — nested 100% pack",
        "",
        f"Reference: WRIVA `{pack}/transforms.json`.",
        f"Estimates: `pose_exports/{{colmap,vggt}}_{label}/transforms.json`.",
        "",
        "Errors after **Sim(3) Umeyama** alignment of camera centers "
        "(scale + rigid) onto the WRIVA frame. Translation in meters; "
        "rotation as geodesic angle in degrees. Frames = intersection of stems.",
        "",
        "| Pose source | n paired | Sim(3) scale | med t (m) | mean t (m) | med R (°) | mean R (°) | ref-only | est-only |",
        "|-------------|---------:|-------------:|----------:|-----------:|----------:|-----------:|---------:|---------:|",
    ]
    for r in results:
        sc = "—" if r["scale"] is None else f"{r['scale']:.4f}"
        def f(v: Optional[float], d: int = 3) -> str:
            return "—" if v is None else f"{v:.{d}f}"

        lines.append(
            f"| {r['pose_source']} | {r['n_paired']} | {sc} | "
            f"{f(r['trans_median_m'])} | {f(r['trans_mean_m'])} | "
            f"{f(r['rot_median_deg'])} | {f(r['rot_mean_deg'])} | "
            f"{r['n_ref_only']} | {r['n_est_only']} |"
        )
    lines.append("")
    lines.append(
        "COLMAP may drop unregistered views (`n_est` < `n_ref`). "
        "Do not interpret raw unaligned center distances — scales differ."
    )
    lines.append("")
    out.write_text("\n".join(lines), encoding="utf-8")


def write_csv(results: List[Dict[str, Any]], out: Path) -> None:
    fields = [
        "pose_source",
        "n_paired",
        "sim3_scale",
        "trans_median_m",
        "trans_mean_m",
        "rot_median_deg",
        "rot_mean_deg",
        "n_ref",
        "n_est",
        "n_ref_only",
        "n_est_only",
    ]
    with out.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in results:
            w.writerow(
                {
                    "pose_source": r["pose_source"],
                    "n_paired": r["n_paired"],
                    "sim3_scale": "" if r["scale"] is None else f"{r['scale']:.8f}",
                    "trans_median_m": ""
                    if r["trans_median_m"] is None
                    else f"{r['trans_median_m']:.8f}",
                    "trans_mean_m": ""
                    if r["trans_mean_m"] is None
                    else f"{r['trans_mean_m']:.8f}",
                    "rot_median_deg": ""
                    if r["rot_median_deg"] is None
                    else f"{r['rot_median_deg']:.8f}",
                    "rot_mean_deg": ""
                    if r["rot_mean_deg"] is None
                    else f"{r['rot_mean_deg']:.8f}",
                    "n_ref": r["n_ref"],
                    "n_est": r["n_est"],
                    "n_ref_only": r["n_ref_only"],
                    "n_est_only": r["n_est_only"],
                }
            )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--pack", type=Path, default=None)
    ap.add_argument("--label", type=str, default="nested_100pct")
    ap.add_argument("--out-md", type=Path, default=None)
    ap.add_argument("--out-csv", type=Path, default=None)
    args = ap.parse_args()

    user = os.environ.get("USER") or getpass.getuser()
    exports = Path(f"/scratch/{user}/wriva/wriva_work_exports")
    pack = args.pack or (exports / "t02_v01_s00_input_nested_100")
    wriva_work = Path(__file__).resolve().parent.parent
    results_dir = wriva_work.parent / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    ref_path = pack / "transforms.json"
    colmap_path = pack / "pose_exports" / f"colmap_{args.label}" / "transforms.json"
    vggt_path = pack / "pose_exports" / f"vggt_{args.label}" / "transforms.json"

    if not ref_path.is_file():
        raise SystemExit(f"Missing reference transforms: {ref_path}")

    ref = load_c2w_by_stem(ref_path)
    results: List[Dict[str, Any]] = []
    for name, path in (("COLMAP", colmap_path), ("VGGT", vggt_path)):
        if not path.is_file():
            print(f"WARN: missing {path}")
            results.append(
                {
                    "pose_source": name,
                    "n_ref": len(ref),
                    "n_est": 0,
                    "n_paired": 0,
                    "n_ref_only": len(ref),
                    "n_est_only": 0,
                    "scale": None,
                    "trans_median_m": None,
                    "trans_mean_m": None,
                    "rot_median_deg": None,
                    "rot_mean_deg": None,
                    "per_frame": [],
                }
            )
            continue
        est = load_c2w_by_stem(path)
        r = evaluate_pair(ref, est, name)
        results.append(r)
        print(
            f"{name}: n={r['n_paired']} scale={r['scale']:.4f} "
            f"t_med={r['trans_median_m']:.4f}m t_mean={r['trans_mean_m']:.4f}m "
            f"R_med={r['rot_median_deg']:.3f}° R_mean={r['rot_mean_deg']:.3f}°"
        )

    out_md = args.out_md or (wriva_work / "POSE_ERRORS_NESTED_100.md")
    out_csv = args.out_csv or (results_dir / "pose_errors_nested_100.csv")
    write_markdown(results, pack, args.label, out_md)
    write_csv(results, out_csv)
    print(f"Wrote {out_md}")
    print(f"Wrote {out_csv}")


if __name__ == "__main__":
    main()
