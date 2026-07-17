#!/usr/bin/env python3
"""
Per-image PSNR / SSIM / LPIPS for a trained Nerfstudio checkpoint (e.g. Nerfacto).

Uses the same metric definitions as training eval (model.get_image_metrics_and_images).
Writes JSON suitable for GitHub issue notes; optional CSV and saved eval RGB composites.

Examples:
  python run_nerf_metrics.py --load-config outputs/.../config.yml --output-json metrics.json
  python run_nerf_metrics.py --load-config config.yml --output-json m.json --split val --top-k 10 --render-dir ./eval_vis
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import torch
from torchvision.utils import save_image
from tqdm import tqdm

from nerfstudio.utils.eval_utils import eval_setup


def _mean_std(values: List[float]) -> tuple[float, float]:
    t = torch.tensor(values, dtype=torch.float64)
    return float(t.mean().item()), float(t.std(unbiased=False).item())


def _top_k_worst(rows: List[Dict[str, Any]], k: int) -> Dict[str, Any]:
    """Lower PSNR/SSIM and higher LPIPS are worse."""
    if k <= 0 or not rows:
        return {}
    out: Dict[str, Any] = {}
    out["lowest_psnr"] = sorted(rows, key=lambda r: r["psnr"])[:k]
    out["lowest_ssim"] = sorted(rows, key=lambda r: r["ssim"])[:k]
    out["highest_lpips"] = sorted(rows, key=lambda r: r["lpips"], reverse=True)[:k]
    return out


def main() -> None:
    p = argparse.ArgumentParser(description="NeRF per-image PSNR/SSIM/LPIPS (Nerfstudio)")
    p.add_argument("--load-config", type=Path, required=True, help="Path to config.yml from training output")
    p.add_argument("--output-json", type=Path, required=True, help="Write aggregate + per-image metrics here")
    p.add_argument(
        "--split",
        choices=("test", "val"),
        default="test",
        help="Eval split: test (default) or val — must match how the dataparser defines splits",
    )
    p.add_argument("--render-dir", type=Path, default=None, help="If set, save eval_*_img_*.png composites like ns-eval")
    p.add_argument(
        "--pair-dir",
        type=Path,
        default=None,
        help="If set, save separate gt_XXXX.png / pred_XXXX.png for DreamSim (stem-indexed)",
    )
    p.add_argument("--output-csv", type=Path, default=None, help="Optional per-image CSV")
    p.add_argument("--top-k", type=int, default=10, help="Include worst-k frames by each metric (0 to disable)")
    p.add_argument(
        "--eval-num-rays-per-chunk",
        type=int,
        default=None,
        help="Override eval chunk size (VRAM vs speed)",
    )
    args = p.parse_args()

    test_mode = "val" if args.split == "val" else "test"
    config, pipeline, checkpoint_path, step = eval_setup(
        args.load_config,
        eval_num_rays_per_chunk=args.eval_num_rays_per_chunk,
        test_mode=test_mode,  # type: ignore[arg-type]
    )

    dm = pipeline.datamanager
    assert hasattr(dm, "fixed_indices_eval_dataloader"), (
        "Datamanager must expose fixed_indices_eval_dataloader (full-image eval). "
        "If this fails, your method/datamanager may not support full-image metrics."
    )

    data_loader = dm.fixed_indices_eval_dataloader
    eval_ds = dm.eval_dataset
    assert eval_ds is not None

    pipeline.eval()
    rows: List[Dict[str, Any]] = []
    if args.render_dir is not None:
        args.render_dir.mkdir(parents=True, exist_ok=True)
    if args.pair_dir is not None:
        args.pair_dir.mkdir(parents=True, exist_ok=True)

    image_prefix = "eval"
    if isinstance(data_loader, list):
        items = data_loader
    else:
        items = list(data_loader)

    for idx, (camera, batch) in enumerate(tqdm(items, desc="eval images")):
        t0 = time.time()
        with torch.no_grad():
            outputs = pipeline.model.get_outputs_for_camera(camera=camera)
            height, width = int(camera.height.item()), int(camera.width.item())
            num_rays = height * width
            metrics_dict, image_dict = pipeline.model.get_image_metrics_and_images(outputs, batch)

        sec = time.time() - t0
        metrics_dict = dict(metrics_dict)
        metrics_dict["num_rays_per_sec"] = float(num_rays / max(sec, 1e-9))
        metrics_dict["fps"] = float(metrics_dict["num_rays_per_sec"] / max(height * width, 1))

        image_idx = batch.get("image_idx")
        if image_idx is not None:
            ii = int(image_idx.item()) if hasattr(image_idx, "item") else int(image_idx)
        else:
            ii = idx
        img_path = eval_ds.image_filenames[ii]

        row = {
            "frame_index": idx,
            "image_idx": ii,
            "image_filename": str(img_path),
            "image_stem": Path(img_path).stem,
            "psnr": float(metrics_dict["psnr"]),
            "ssim": float(metrics_dict["ssim"]),
            "lpips": float(metrics_dict["lpips"]),
        }
        rows.append(row)

        if args.render_dir is not None:
            for key in image_dict.keys():
                image = image_dict[key]
                save_image(
                    image.permute(2, 0, 1).cpu(),
                    args.render_dir / f"{image_prefix}_{key}_{idx:04d}.png",
                )

        if args.pair_dir is not None:
            # Prefer explicit rgb keys; fall back to splitting the composite "img".
            gt_t = None
            pred_t = None
            for gk in ("gt", "ground_truth", "rgb_gt"):
                if gk in image_dict:
                    gt_t = image_dict[gk]
                    break
            for pk in ("rgb", "predicted", "rgb_pred"):
                if pk in image_dict:
                    pred_t = image_dict[pk]
                    break
            if (gt_t is None or pred_t is None) and "img" in image_dict:
                comp = image_dict["img"]
                # HWC tensor, horizontal GT|pred
                w = int(comp.shape[1])
                mid = w // 2
                gt_t = comp[:, :mid, :]
                pred_t = comp[:, mid : mid + mid, :]
            if gt_t is not None and pred_t is not None:
                stem = Path(img_path).stem
                save_image(gt_t.permute(2, 0, 1).cpu().clamp(0, 1), args.pair_dir / f"gt_{stem}.png")
                save_image(pred_t.permute(2, 0, 1).cpu().clamp(0, 1), args.pair_dir / f"pred_{stem}.png")

    psnrs = [r["psnr"] for r in rows]
    ssims = [r["ssim"] for r in rows]
    lpipss = [r["lpips"] for r in rows]
    psnr_m, psnr_s = _mean_std(psnrs)
    ssim_m, ssim_s = _mean_std(ssims)
    lpips_m, lpips_s = _mean_std(lpipss)

    payload: Dict[str, Any] = {
        "experiment_name": config.experiment_name,
        "method_name": config.method_name,
        "checkpoint": str(checkpoint_path),
        "step": step,
        "split": args.split,
        "num_images": len(rows),
        "aggregate": {
            "psnr": psnr_m,
            "psnr_std": psnr_s,
            "ssim": ssim_m,
            "ssim_std": ssim_s,
            "lpips": lpips_m,
            "lpips_std": lpips_s,
        },
        "per_image": rows,
        "worst_by_metric": _top_k_worst(rows, args.top_k),
    }

    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Wrote {args.output_json}")

    if args.output_csv is not None:
        args.output_csv.parent.mkdir(parents=True, exist_ok=True)
        with args.output_csv.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(
                f,
                fieldnames=["frame_index", "image_idx", "image_stem", "psnr", "ssim", "lpips", "image_filename"],
            )
            w.writeheader()
            for r in rows:
                w.writerow(
                    {
                        "frame_index": r["frame_index"],
                        "image_idx": r["image_idx"],
                        "image_stem": r["image_stem"],
                        "psnr": r["psnr"],
                        "ssim": r["ssim"],
                        "lpips": r["lpips"],
                        "image_filename": r["image_filename"],
                    }
                )
        print(f"Wrote {args.output_csv}")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        sys.exit(130)
