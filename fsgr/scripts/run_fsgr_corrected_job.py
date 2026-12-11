"""Frozen-source Slurm stages for the corrected FSGR reconstruction experiment."""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
from pathlib import Path
import subprocess
import sys


def run(command, cwd):
    print("Running:", " ".join(map(str, command)), flush=True)
    subprocess.run(list(map(str, command)), cwd=cwd, input="y\n", text=True, check=True)


def training_command(manifest, variant, smoke=False):
    settings = manifest["variants"][variant]
    method = settings["method"]
    output = Path(manifest["output_dir"]) / ("preflight_smoke" if smoke else variant)
    command = [str(Path(sys.executable).parent / "ns-train"), method,
        "--max-num-iterations", str(3 if smoke else manifest["max_iterations"]),
        "--machine.seed", str(manifest["seed"]),
        "--experiment-name", "reconstruction", "--timestamp", "corrected",
        "--viewer.quit-on-train-completion", "True", "--vis", "tensorboard",
        "--output-dir", str(output),
        "--pipeline.model.cull-scale-thresh", "0.5",
        "--pipeline.model.cull-alpha-thresh", "0.005",
        "--pipeline.model.densify-grad-thresh", "0.0004"]
    if method == "fsgr":
        command += ["--pipeline.model.alpha", "1.0",
            "--pipeline.model.beta", str(settings["beta"]),
            "--pipeline.model.densify-saliency-lambda", str(settings["dens"]),
            "--pipeline.model.saliency-weighted-l1", str(settings["weighted"]),
            "--pipeline.model.saliency-l1-lambda", "1.0",
            "--pipeline.model.normalize-saliency-weights", "True",
            "--pipeline.model.enable-perceptual-loss", str(settings["beta"] > 0),
            "--pipeline.model.perceptual-gradient-checkpointing", "True",
            "--pipeline.model.vggt-checkpoint", manifest["checkpoint"],
            "--pipeline.model.feature-cache-dir", manifest["cache"]]
    command += ["nerfstudio-data", "--data", manifest["pack"], "--downscale-factor", "4"]
    return command, output


def preflight(manifest, run_dir):
    import numpy as np
    import torch
    from fsgr.feature_cache import FeatureCache
    from fsgr.feature_extraction import select_perceptual_tokens
    from fsgr.feature_steered_strategy import sample_saliency_at_means2d
    from fsgr.losses import perceptual_vggt
    from fsgr.precompute_features import _load_image_chw
    from fsgr.vggt_backbone import load_frozen_vggt, vggt_aggregate

    if not torch.cuda.is_available():
        raise RuntimeError("The Slurm preflight requires a CUDA GPU")
    from torch.utils.cpp_extension import CUDA_HOME
    from gsplat.cuda._backend import _C
    if CUDA_HOME is None or _C is None:
        raise RuntimeError("gsplat CUDA backend unavailable: verify nvcc and the CUDA module")
    torch.manual_seed(manifest["seed"])
    torch.cuda.reset_peak_memory_stats()
    cache = FeatureCache(manifest["cache"])
    stem = "image_000094"
    entry = next(e for e in cache.entries() if e.stem == stem)
    guide = cache.load(stem, device=torch.device("cuda"))
    path = next((Path(manifest["pack"]) / "images").glob(stem + ".*"))
    rgb = torch.from_numpy(_load_image_chw(path, entry.image_h)).to("cuda")
    rgb = (rgb * .8).unsqueeze(0).unsqueeze(0).requires_grad_(True)
    model = load_frozen_vggt(manifest["checkpoint"], device=torch.device("cuda"))
    layers, start = vggt_aggregate(model, rgb, checkpoint_forward=True)
    tokens = select_perceptual_tokens(layers, start)
    loss = .1 * perceptual_vggt(tokens, guide.tokens)
    gradient = torch.autograd.grad(loss, rgb)[0]
    if not torch.isfinite(gradient).all() or gradient.norm() <= 0:
        raise RuntimeError("Pretrained VGGT failed to deliver a finite nonzero RGB gradient")
    if any(p.requires_grad or p.grad is not None for p in model.parameters()):
        raise RuntimeError("Guide weights must remain frozen")
    for width, height in [(252, 189), (504, 378), (1008, 756)]:
        points = torch.tensor([[0., 0.], [width-1., height-1.], [width//2, height//2]], device="cuda")
        expected = torch.nn.functional.interpolate(guide.saliency[None, None],
            size=(height, width), mode="bilinear", align_corners=False)[0, 0]
        actual = sample_saliency_at_means2d(guide.saliency, points, width, height)
        torch.testing.assert_close(actual, expected[points[:, 1].long(), points[:, 0].long()])
    result = {"rgb_gradient_norm": float(gradient.norm()), "weighted_perceptual_loss": float(loss),
        "peak_gpu_memory_bytes": torch.cuda.max_memory_allocated(),
        "frozen_guide": True, "saliency_registration": "passed", "gpu": torch.cuda.get_device_name(),
        "cuda_toolkit": str(CUDA_HOME), "torch_cuda": torch.version.cuda,
        "gsplat_cuda_backend": "loaded"}
    (run_dir / "preflight_guide.json").write_text(json.dumps(result, indent=2) + "\n")
    print("Guide and CUDA preflight:", result, flush=True)
    del model, layers, tokens, loss, gradient, rgb, guide
    gc.collect()
    torch.cuda.empty_cache()
    command, output = training_command(manifest, "A4_full", smoke=True)
    if output.exists():
        raise RuntimeError(f"Smoke output already exists: {output}; inspect before retrying")
    run(command, manifest["pack"])
    result["three_step_full_model_smoke"] = "passed"
    (run_dir / "preflight.json").write_text(json.dumps(result, indent=2) + "\n")


def evaluate(manifest, variant, run_dir):
    output = Path(manifest["output_dir"]) / variant
    configs = list(output.rglob("config.yml"))
    if len(configs) != 1:
        raise RuntimeError(f"Expected exactly one config under {output}: {configs}")
    metrics = output / "metrics"
    metrics.mkdir(exist_ok=True)
    scripts = run_dir / "source/scripts"
    run([sys.executable, scripts / "run_nerf_metrics.py", "--load-config", configs[0],
         "--output-json", metrics / "metrics.json", "--output-csv", metrics / "metrics.csv",
         "--split", "test", "--render-dir", metrics / "renders", "--pair-dir", metrics / "pairs"],
        manifest["pack"])
    # DreamSim is a different environment. Its PYTHONPATH is harmless here:
    # the metric script does not import the FSGR/VGGT packages.
    run([manifest["dreamsim_python"], scripts / "run_dreamsim_metrics.py",
         "--pair-dir", metrics / "pairs", "--metrics-json", metrics / "metrics.json",
         "--dreamsim-type", "open_clip_vitb32", "--output-json", metrics / "with_dreamsim.json",
         "--output-csv", metrics / "with_dreamsim.csv"], manifest["pack"])
    data = json.loads((metrics / "with_dreamsim.json").read_text())
    expected = {Path(p).stem for p in json.loads((Path(manifest["pack"]) / "transforms.json").read_text())["test_filenames"]}
    if data["step"] != manifest["max_iterations"] - 1:
        raise RuntimeError("Metrics are from the wrong checkpoint step")
    if {row["image_stem"] for row in data["per_image"]} != expected:
        raise RuntimeError("Evaluation stems differ from the requested test views")
    if data["aggregate"]["dreamsim_type"] != "open_clip_vitb32":
        raise RuntimeError("Wrong DreamSim backbone")
    (run_dir / (variant + "_metrics.json")).write_text(json.dumps(data, indent=2) + "\n")
    print(variant, data["aggregate"], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--stage", choices=["preflight", "train", "evaluate"], required=True)
    parser.add_argument("--variant", default="")
    args = parser.parse_args()
    manifest = json.loads((args.run_dir / "manifest.json").read_text())
    for name, expected in manifest["source_sha256"].items():
        if hashlib.sha256((args.run_dir / "source" / name).read_bytes()).hexdigest() != expected:
            raise RuntimeError(f"Source snapshot changed: {name}")
    if hashlib.sha256((Path(manifest["pack"]) / "transforms.json").read_bytes()).hexdigest() != manifest["transforms_sha256"]:
        raise RuntimeError("Dataset transforms changed since submission")
    if hashlib.sha256((Path(manifest["cache"]) / "index.json").read_bytes()).hexdigest() != manifest["cache_index_sha256"]:
        raise RuntimeError("Feature cache index changed since submission")
    import fsgr
    print("Using FSGR source:", fsgr.__file__, flush=True)
    if args.stage == "preflight":
        preflight(manifest, args.run_dir)
    elif args.stage == "train":
        command, output = training_command(manifest, args.variant)
        if output.exists():
            raise RuntimeError(f"Training output already exists: {output}; refusing to mix runs")
        run(command, manifest["pack"])
    else:
        evaluate(manifest, args.variant, args.run_dir)


if __name__ == "__main__":
    main()
