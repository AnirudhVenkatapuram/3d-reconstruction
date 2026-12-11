#!/usr/bin/env python3
"""
Score DreamSim distance on saved GT/pred pairs (dedicated dreamsim env).

Accepts either:
  1) Separate files:  gt_XXXX.png + pred_XXXX.png  (preferred; from run_nerf_metrics --pair-dir)
  2) Nerfstudio composites: eval_img_XXXX.png  (horizontal GT|pred concat)

Merges into an existing metrics JSON/CSV or writes a sidecar.

Examples:
  python run_dreamsim_metrics.py \\
    --pair-dir .../renders_nerfacto_.../pairs \\
    --metrics-json .../nerfacto_explicit_100pct_11586729.json

  python run_dreamsim_metrics.py \\
    --composite-dir .../renders_fsgr_explicit_100pct_12807846 \\
    --metrics-json .../fsgr_explicit_100pct_12807846.json \\
    --stems-from-json
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
from PIL import Image
from tqdm import tqdm


def _mean_std(values: List[float]) -> Tuple[float, float]:
    if not values:
        return float("nan"), float("nan")
    t = torch.tensor(values, dtype=torch.float64)
    return float(t.mean().item()), float(t.std(unbiased=False).item())


def _load_rgb(path: Path) -> Image.Image:
    return Image.open(path).convert("RGB")


def _split_composite(path: Path) -> Tuple[Image.Image, Image.Image]:
    """Split horizontal GT|pred composite into two equal-width halves."""
    im = _load_rgb(path)
    w, h = im.size
    mid = w // 2
    gt = im.crop((0, 0, mid, h))
    pred = im.crop((mid, 0, mid + mid, h))  # drop odd leftover column if any
    return gt, pred


def _discover_separate_pairs(pair_dir: Path) -> List[Tuple[str, Path, Path]]:
    """Return (key, gt_path, pred_path) sorted by key."""
    gts = {p.stem.replace("gt_", "", 1): p for p in pair_dir.glob("gt_*")}
    preds = {p.stem.replace("pred_", "", 1): p for p in pair_dir.glob("pred_*")}
    keys = sorted(set(gts) & set(preds))
    missing_gt = sorted(set(preds) - set(gts))
    missing_pred = sorted(set(gts) - set(preds))
    if missing_gt:
        print(f"WARN: pred without gt: {missing_gt[:5]}...", file=sys.stderr)
    if missing_pred:
        print(f"WARN: gt without pred: {missing_pred[:5]}...", file=sys.stderr)
    return [(k, gts[k], preds[k]) for k in keys]


def _discover_composites(composite_dir: Path) -> List[Tuple[str, Path]]:
    files = sorted(composite_dir.glob("eval_img_*.png"))
    out: List[Tuple[str, Path]] = []
    for p in files:
        # eval_img_0000 -> 0000
        key = p.stem.replace("eval_img_", "", 1)
        out.append((key, p))
    return out


def _stems_from_metrics(metrics: Dict[str, Any]) -> List[str]:
    rows = metrics.get("per_image") or []
    return [str(r.get("image_stem") or r.get("image_filename") or i) for i, r in enumerate(rows)]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--pair-dir", type=Path, help="Directory with gt_*/pred_* PNGs")
    g.add_argument("--composite-dir", type=Path, help="Directory with eval_img_*.png composites")
    p.add_argument("--metrics-json", type=Path, default=None, help="Existing metrics JSON to merge into")
    p.add_argument(
        "--stems-from-json",
        action="store_true",
        help="Align composite indices to per_image stems in --metrics-json (by frame order)",
    )
    p.add_argument("--output-json", type=Path, default=None, help="Write merged/sidecar JSON (default: overwrite metrics-json or <dir>/dreamsim.json)")
    p.add_argument("--output-csv", type=Path, default=None, help="Optional per-image CSV with dreamsim column")
    p.add_argument("--device", type=str, default=None, help="cuda / cpu (default: cuda if available)")
    p.add_argument(
        "--cache-dir",
        type=Path,
        default=None,
        help="DreamSim weight cache (default: $DREAMSIM_CACHE_DIR or /scratch/$USER/models/dreamsim)",
    )
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument(
        "--dreamsim-type",
        type=str,
        default=None,
        help=(
            "DreamSim backbone (default: env DREAMSIM_TYPE or 'ensemble'). "
            "Use open_clip_vitb32 for WRIVA/ULTRRA protocol match."
        ),
    )
    args = p.parse_args()

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    user = os.environ.get("USER", "user")
    cache = args.cache_dir or Path(
        os.environ.get("DREAMSIM_CACHE_DIR", f"/scratch/{user}/models/dreamsim")
    )
    cache.mkdir(parents=True, exist_ok=True)
    dreamsim_type = (
        args.dreamsim_type
        or os.environ.get("DREAMSIM_TYPE")
        or "ensemble"
    )

    metrics: Optional[Dict[str, Any]] = None
    if args.metrics_json is not None:
        metrics = json.loads(args.metrics_json.read_text(encoding="utf-8"))

    pairs_rgb: List[Tuple[str, Image.Image, Image.Image]] = []
    if args.pair_dir is not None:
        for key, gt_p, pred_p in _discover_separate_pairs(args.pair_dir):
            pairs_rgb.append((key, _load_rgb(gt_p), _load_rgb(pred_p)))
    else:
        comps = _discover_composites(args.composite_dir)
        stems: Optional[Sequence[str]] = None
        if args.stems_from_json:
            if metrics is None:
                raise SystemExit("--stems-from-json requires --metrics-json")
            stems = _stems_from_metrics(metrics)
            if len(stems) != len(comps):
                print(
                    f"WARN: metrics has {len(stems)} stems but {len(comps)} composites; "
                    "pairing by min length index order",
                    file=sys.stderr,
                )
        for i, (key, path) in enumerate(comps):
            label = key
            if stems is not None and i < len(stems):
                label = stems[i]
            gt, pred = _split_composite(path)
            pairs_rgb.append((label, gt, pred))

    if not pairs_rgb:
        raise SystemExit("No image pairs found to score")

    print(
        f"Loading DreamSim type={dreamsim_type} on {device}, "
        f"cache={cache}, n={len(pairs_rgb)}"
    )
    import dreamsim as dreamsim_pkg
    from dreamsim import dreamsim

    dreamsim_version = getattr(dreamsim_pkg, "__version__", "unknown")
    model, preprocess = dreamsim(
        pretrained=True,
        dreamsim_type=dreamsim_type,
        device=device,
        cache_dir=str(cache),
    )
    model.eval()

    distances: List[float] = []
    rows_out: List[Dict[str, Any]] = []

    bs = max(1, int(args.batch_size))
    with torch.no_grad():
        for start in tqdm(range(0, len(pairs_rgb), bs), desc="dreamsim"):
            chunk = pairs_rgb[start : start + bs]
            gts = torch.cat([preprocess(im) for _, im, _ in chunk], dim=0).to(device)
            preds = torch.cat([preprocess(im) for _, _, im in chunk], dim=0).to(device)
            dist = model(gts, preds)
            if dist.ndim == 0:
                dist_list = [float(dist.item())]
            else:
                dist_list = [float(x) for x in dist.detach().cpu().flatten().tolist()]
            for (label, _, _), dval in zip(chunk, dist_list):
                distances.append(dval)
                rows_out.append({"key": label, "dreamsim": dval})

    d_mean, d_std = _mean_std(distances)

    if metrics is None:
        payload: Dict[str, Any] = {
            "num_images": len(rows_out),
            "aggregate": {
                "dreamsim": d_mean,
                "dreamsim_std": d_std,
                "dreamsim_type": dreamsim_type,
                "dreamsim_version": dreamsim_version,
            },
            "per_image": rows_out,
            "dreamsim_source": {
                "pair_dir": str(args.pair_dir) if args.pair_dir else None,
                "composite_dir": str(args.composite_dir) if args.composite_dir else None,
                "device": device,
                "cache_dir": str(cache),
                "dreamsim_type": dreamsim_type,
                "dreamsim_version": dreamsim_version,
            },
        }
    else:
        payload = dict(metrics)
        agg = dict(payload.get("aggregate") or {})
        agg["dreamsim"] = d_mean
        agg["dreamsim_std"] = d_std
        payload["aggregate"] = agg

        per = list(payload.get("per_image") or [])
        # Match by stem/key when possible; else by index.
        by_stem = {str(r.get("image_stem")): r for r in per if r.get("image_stem") is not None}
        for i, r in enumerate(rows_out):
            key = str(r["key"])
            target = None
            if key in by_stem:
                target = by_stem[key]
            elif i < len(per):
                target = per[i]
            if target is not None:
                target["dreamsim"] = r["dreamsim"]
            else:
                per.append({"image_stem": key, "dreamsim": r["dreamsim"]})
        payload["per_image"] = per

        worst = dict(payload.get("worst_by_metric") or {})
        ranked = sorted(per, key=lambda r: float(r.get("dreamsim", float("nan"))), reverse=True)
        worst["highest_dreamsim"] = [
            {k: x.get(k) for k in ("image_stem", "image_filename", "psnr", "ssim", "lpips", "dreamsim") if k in x}
            for x in ranked[:10]
            if "dreamsim" in x
        ]
        payload["worst_by_metric"] = worst
        payload["dreamsim_source"] = {
            "pair_dir": str(args.pair_dir) if args.pair_dir else None,
            "composite_dir": str(args.composite_dir) if args.composite_dir else None,
            "device": device,
            "cache_dir": str(cache),
            "dreamsim_type": dreamsim_type,
            "dreamsim_version": dreamsim_version,
        }
        agg["dreamsim_type"] = dreamsim_type
        agg["dreamsim_version"] = dreamsim_version
        payload["aggregate"] = agg

    out_json = args.output_json
    if out_json is None:
        if args.metrics_json is not None:
            out_json = args.metrics_json
        elif args.pair_dir is not None:
            out_json = args.pair_dir / "dreamsim.json"
        else:
            out_json = args.composite_dir / "dreamsim.json"

    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {out_json}")
    print(f"DreamSim mean±std: {d_mean:.4f} ± {d_std:.4f} (n={len(distances)})")

    if args.output_csv is not None:
        args.output_csv.parent.mkdir(parents=True, exist_ok=True)
        fieldnames = ["frame_index", "image_idx", "image_stem", "psnr", "ssim", "lpips", "dreamsim", "image_filename"]
        with args.output_csv.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
            w.writeheader()
            if metrics is not None:
                for r in payload.get("per_image") or []:
                    w.writerow(r)
            else:
                for i, r in enumerate(rows_out):
                    w.writerow({"frame_index": i, "image_stem": r["key"], "dreamsim": r["dreamsim"]})
        print(f"Wrote {args.output_csv}")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        sys.exit(130)
