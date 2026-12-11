"""Read-only FSGR audit; writes diagnostics beside this script, never into runs.

Run with the ns2 Python. No GPU, VGGT weights, network, or retraining required.
"""
from __future__ import annotations

import argparse
import csv
import json
import struct
import sys
from pathlib import Path


def scalar_events(path):
    # Skip large image records rather than loading hundreds of MB of PNGs.
    from tensorboard.compat.proto import event_pb2

    result = {}
    with path.open("rb") as stream:
        while header := stream.read(12):
            if len(header) != 12:
                break
            length = struct.unpack("<Q", header[:8])[0]
            if length > 16384:
                stream.seek(length + 4, 1)
                continue
            event = event_pb2.Event.FromString(stream.read(length))
            stream.read(4)
            for value in event.summary.value:
                if value.HasField("simple_value"):
                    result.setdefault(value.tag, []).append((event.step, value.simple_value))
    return {k: {"count": len(v), "first": v[0], "last": v[-1]}
            for k, v in result.items() if any(x in k for x in
                ("perceptual_vggt", "main_loss", "scale_reg", "gaussian_count"))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument("--pack", type=Path, default=Path(
        "/scratch/qzf7nj/wriva/wriva_work_exports/t02_v01_s00_input_nested_100_train_incl"))
    parser.add_argument("--out", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--checkpoints", action="store_true", help="Inspect tensor metadata and scales using mmap")
    args = parser.parse_args()
    sys.path.insert(0, str(args.root / "fsgr"))
    import numpy as np
    import torch
    import yaml
    from PIL import Image
    from fsgr.vggt_backbone import vggt_aggregate
    from fsgr.losses import perceptual_vggt
    from fsgr.feature_steered_strategy import sample_saliency_at_means2d

    torch.manual_seed(0)
    torch.set_num_threads(2)
    args.out.mkdir(parents=True, exist_ok=True)
    metrics = args.pack / "metrics_eval_locked_v2_explicit_split"
    table = args.root / "github/jhapl-nerf/results/paper2_fsgr_train_incl.csv"
    with table.open() as stream:
        rows = list(csv.DictReader(stream))
    result = {"pack": str(args.pack), "variants": {}, "probes": {}}
    per_view = []
    baseline_gt = {}
    baseline_ds = {}
    tags = ["gs_nested_tit"] + ["fsgr_p2_tit_" + row["variant"] for row in rows[1:]]
    for row, tag in zip(rows, tags):
        path = metrics / Path(row["json"]).name
        data = json.loads(path.read_text())
        details = {"source": str(path), "aggregate": data["aggregate"],
                   "step": data["step"], "num_images": data["num_images"]}
        result["variants"][row["variant"]] = details
        composites = Path(data["dreamsim_source"]["composite_dir"])
        for i, view in enumerate(data["per_image"]):
            stem = view["image_stem"]
            pixels = np.array(Image.open(composites / f"eval_img_{i:04d}.png").convert("RGB"))
            mid = pixels.shape[1] // 2
            gt, pred = pixels[:, :mid], pixels[:, mid:2*mid]
            baseline_gt.setdefault(stem, gt)
            baseline_ds.setdefault(stem, view["dreamsim"])
            mse = np.mean(((gt.astype(float) - pred.astype(float)) / 255) ** 2)
            per_view.append({"variant": row["variant"], "stem": stem,
                "dreamsim": view["dreamsim"], "delta_vs_baseline": view["dreamsim"] - baseline_ds[stem],
                "psnr": view["psnr"], "psnr_from_png": float(-10*np.log10(mse)),
                "gt_equal_baseline": bool(np.array_equal(gt, baseline_gt[stem]))})
        details["scalar_events"] = scalar_events(next((args.pack / tag).rglob("events.*")))
        if args.checkpoints:
            state = torch.load(next((args.pack / tag).rglob("*.ckpt")),
                               mmap=True, map_location="cpu", weights_only=False)["pipeline"]
            scales = state["_model.gauss_params.scales"].exp().amax(-1)
            details["checkpoint"] = {"gaussians": len(scales),
                "vggt_tensor_count": sum("_vggt" in k for k in state),
                "max_scale": float(scales.max()), "scale_over_0_5": int((scales > .5).sum())}

    result["sweeps"] = {p.name: json.loads(p.read_text())["aggregate"] for p in
        sorted(metrics.glob("fsgr_train_incl_sweep_*open_clip_vitb32.json"))}
    cache_means = []
    for path in sorted((args.pack / "fsgr_cache").glob("*.npz")):
        with np.load(path) as data:
            cache_means.append(float(data["saliency"].astype(np.float32).mean()))
    result["cache"] = {"entries": len(cache_means), "mean_saliency": float(np.mean(cache_means)),
                       "min_image_mean": min(cache_means), "max_image_mean": max(cache_means)}

    # A differentiable, frozen stand-in isolates the production wrapper itself.
    class MiniVGGT(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.proj = torch.nn.Conv2d(3, 8, 2, 2, bias=False)
            self.requires_grad_(False)

        def aggregator(self, images):
            b, s, c, h, w = images.shape
            tokens = self.proj(images.reshape(b*s, c, h, w)).flatten(2).transpose(1, 2)
            return [tokens.reshape(b, s, -1, 8)], 0

    model = MiniVGGT()
    image = torch.rand(1, 1, 3, 8, 8, requires_grad=True)
    target = model.aggregator(torch.rand_like(image))[0][0].detach()
    tokens = vggt_aggregate(model, image)[0][0]
    perceptual = perceptual_vggt(tokens, target)
    direct = perceptual_vggt(model.aggregator(image)[0][0], target)
    direct.backward()
    result["probes"]["perceptual"] = {"wrapper_tokens_require_grad": tokens.requires_grad,
        "wrapper_loss_requires_grad": perceptual.requires_grad,
        "direct_frozen_model_input_gradient_norm": float(image.grad.norm())}
    grads = []
    for beta in [0., .1, .2]:
        x = image.detach().clone().requires_grad_(True)
        token = vggt_aggregate(model, x)[0][0]
        loss = x.abs().mean() + beta * perceptual_vggt(token, target)
        grads.append(torch.autograd.grad(loss, x)[0])
    result["probes"]["beta_gradient_max_difference"] = float(max((g-grads[0]).abs().max() for g in grads))
    xy = torch.tensor([[100., 100.], [504., 378.], [800., 600.], [1007., 755.]])
    samples = sample_saliency_at_means2d(torch.ones(518, 518), xy, 1008, 756)
    result["probes"]["saliency"] = {"render_wh": [1008, 756], "cache_wh": [518, 518],
        "render_pixels": xy.tolist(), "actual_samples": samples.tolist(),
        "expected_samples": [1.] * len(xy), "approx_guided_area_fraction": 518**2/(1008*756)}

    base_config = yaml.load(next((args.pack / tags[0]).rglob("config.yml")).read_text(), Loader=yaml.BaseLoader)
    full_config = yaml.load(next((args.pack / tags[-1]).rglob("config.yml")).read_text(), Loader=yaml.BaseLoader)
    differences = {}
    def compare(a, b, prefix=""):
        if isinstance(a, dict) and isinstance(b, dict):
            for key in sorted(a.keys() | b.keys()):
                compare(a.get(key), b.get(key), prefix + key + ".")
        elif a != b:
            differences[prefix.rstrip(".")] = [a, b]
    compare(base_config, full_config)
    result["config_differences"] = differences
    (args.out / "audit.json").write_text(json.dumps(result, indent=2) + "\n")
    with (args.out / "per_view.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(per_view[0]))
        writer.writeheader()
        writer.writerows(per_view)
    print(json.dumps({"probes": result["probes"], "cache": result["cache"]}, indent=2))
    print(f"Wrote {args.out / 'audit.json'} and {args.out / 'per_view.csv'}")


if __name__ == "__main__":
    main()
