"""Finite native-optimizer continuation on a pinned Splatfacto base.

Validation-only scoring; the reporting-test evaluator is not used. The
reconstruction training set intentionally includes reporting images; the
held-out track does not. This script does not alter either split.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
import yaml


def save(path, value):
    path.write_text(json.dumps(value, indent=2) + "\n")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run-dir", type=Path, required=True)
    p.add_argument("--arm", choices=["stock", "residual", "wd_r", "wd_r_residual", "native_allocation", "guided_allocation", "fsgr_disabled", "saliency_05", "saliency_10", "saliency_rank", "feature_contrast", "rgb_edges"], required=True)
    p.add_argument("--steps", type=int, required=True)
    p.add_argument("--canary", action="store_true")
    args = p.parse_args()
    run = args.run_dir.resolve()
    spec = json.loads((run / "spec.json").read_text())
    for key, field in (("config", "base_config_sha256"), ("checkpoint", "checkpoint_sha256")):
        if hashlib.sha256(Path(spec[key]).read_bytes()).hexdigest() != spec[field]:
            raise RuntimeError("Base artifact changed: " + key)
    for name, digest in spec["source_sha256"].items():
        if hashlib.sha256((run / "source" / name).read_bytes()).hexdigest() != digest:
            raise RuntimeError("Snapshot changed: " + name)
    out = run / (("canary_" if args.canary else "") + args.arm)
    if out.exists():
        raise RuntimeError("Refusing to overwrite prior attempt: " + str(out))
    out.mkdir()
    torch.set_num_threads(4)
    torch.manual_seed(spec["seed"])
    random.seed(spec["seed"])
    np.random.seed(spec["seed"])
    from fsgr.config import FsgrModelConfig
    from fsgr.research.controls import (
        camera_indices, continuation_config, rebind_loaded_optimizer_parameters, optimizer_snapshot,
        rescale_continuation_learning_rates,
    )
    from nerfstudio.engine.callbacks import TrainingCallbackLocation

    config = continuation_config(yaml.load(Path(spec["config"]).read_text(), Loader=yaml.Loader),
                                 dict(spec, steps=args.steps), out)
    density_mode = args.arm in ("native_allocation", "guided_allocation")
    saliency_mode = args.arm in ("saliency_05", "saliency_10", "saliency_rank", "feature_contrast", "rgb_edges")
    if args.arm != "stock":
        updated = FsgrModelConfig()
        for name, value in vars(config.pipeline.model).items():
            if name != "_target":
                setattr(updated, name, copy.deepcopy(value))
        updated.feature_cache_dir = None
        updated.saliency_weighted_l1 = False
        updated.densify_saliency_lambda = 0.
        updated.vggt_path = str(run / "source/python")
        updated.vggt_checkpoint = spec["vggt_checkpoint"]
        if args.arm == "fsgr_disabled" or saliency_mode:
            updated.guidance_mode = "activation"
            updated.enable_perceptual_loss = False
            updated.beta = 0.
            if saliency_mode:
                updated.feature_cache_dir = spec.get("feature_cache_dirs", {}).get(args.arm, spec["feature_cache_dir"])
                updated.saliency_weighted_l1 = True
                updated.normalize_saliency_weights = True
                updated.saliency_l1_lambda = .5 if args.arm == "saliency_05" else 1.
        if density_mode:
            updated.guidance_mode = "activation"
            updated.enable_perceptual_loss = False
            updated.beta = 0.
            updated.warmup_length = 30100
            updated.stop_split_at = 30300
            updated.reset_alpha_every = 1000000
            updated.cull_alpha_thresh = 0.
            updated.densify_grad_thresh = 1e-9
            updated.max_gaussians = spec["density_budget"]
            if args.arm == "guided_allocation":
                updated.guidance_mode = "residual"
                updated.enable_perceptual_loss = True
                updated.perceptual_target_source = "matched_gt"
                updated.densify_saliency_lambda = 1.
                updated.perceptual_every_n_steps = 5
        if args.arm in ("residual", "wd_r_residual"):
            updated.guidance_mode = "residual"
            updated.beta = 1.
            updated.feature_gradient_ratio = .1
            updated.perceptual_target_source = "matched_gt"
            updated.residual_token_layers = (0, -1)
            updated.perceptual_every_n_steps = 1
        if args.arm in ("wd_r", "wd_r_residual"):
            updated.reconstruction_objective = "wd_r"
            if args.arm == "wd_r":
                updated.enable_perceptual_loss = False
                updated.beta = 0.
        config.pipeline.model = updated
    config.save_config()
    trainer = config.setup(local_rank=0, world_size=1)
    trainer.setup(test_mode="val")
    if trainer._start_step != 30000:
        raise RuntimeError("Expected original step 29999 checkpoint")
    rebound = rebind_loaded_optimizer_parameters(trainer)
    rescale_continuation_learning_rates(trainer.optimizers, spec.get("learning_rate_factor", 1.))
    pipeline = trainer.pipeline
    model = pipeline.model
    if not density_mode and model.strategy.refine_stop_iter > trainer._start_step:
        raise RuntimeError("This pilot requires fixed Gaussian topology")
    dm = pipeline.datamanager
    _ = dm.cached_train
    _ = dm.cached_eval
    train_names = [str(x) for x in dm.train_dataset.image_filenames]
    validation_names = [str(x) for x in dm.eval_dataset.image_filenames]
    transforms = json.loads((Path(spec["pack"]) / "transforms.json").read_text())
    expected_val = {Path(x).stem for x in transforms["val_filenames"]}
    reporting_names = {Path(x).stem for x in transforms["test_filenames"]}
    training_stems = {Path(x).stem for x in train_names}
    guide_audit = None
    if saliency_mode:
        from fsgr.feature_cache import FeatureCache
        cache = FeatureCache(updated.feature_cache_dir)
        if set(cache.stems()) != training_stems:
            raise RuntimeError("Guide cache must contain exactly the training pool")
        if set(model._idx_to_stem.values()) != training_stems:
            raise RuntimeError("Model guide lookup does not match training cameras")
        receipt = Path(updated.feature_cache_dir) / "provenance.json"
        provenance = json.loads(receipt.read_text())
        if provenance["transforms_sha256"] != hashlib.sha256((Path(spec["pack"]) / "transforms.json").read_bytes()).hexdigest():
            raise RuntimeError("Guide cache uses a different canonical pack")
        for name, digest in provenance["cache_sha256"].items():
            if hashlib.sha256((receipt.parent / name).read_bytes()).hexdigest() != digest:
                raise RuntimeError("Guide cache changed: " + name)
        guide_audit = dict(entries=len(cache), train_only=True,
            provenance_sha256=hashlib.sha256(receipt.read_bytes()).hexdigest(),
            normalized_weights=True, saliency_l1_lambda=updated.saliency_l1_lambda)
    if not expected_val or {Path(x).stem for x in validation_names} != expected_val:
        raise RuntimeError("Validation loader does not match the declared selection split")
    # Preserve the base's fixed background rather than adding a new nuisance.
    if model.config.background_color not in ("white", "black"):
        raise RuntimeError("Pilot requires a fixed base background")
    before = optimizer_snapshot(trainer.optimizers)
    gaussians = model.num_points
    order = iter(camera_indices(len(train_names), spec["seed"], args.steps))
    current = {}

    def next_train(step):
        index = next(order)
        camera = dm.train_dataset.cameras[index:index + 1].to(pipeline.device)
        camera.metadata = dict(camera.metadata or {}, cam_idx=index)
        batch = dict(dm.cached_train[index])
        batch["image"] = batch["image"].to(pipeline.device)
        current.update(index=index, image=train_names[index])
        return camera, batch

    dm.next_train = next_train

    def validation(label):
        from PIL import Image
        from torchmetrics.functional.image import peak_signal_noise_ratio, structural_similarity_index_measure
        from torchmetrics.image.lpip import LearnedPerceptualImagePatchSimilarity
        metric = LearnedPerceptualImagePatchSimilarity(net_type="alex", normalize=True).to(pipeline.device)
        pairs = out / label / "pairs"
        pairs.mkdir(parents=True)
        rows = []
        pipeline.eval()
        with torch.no_grad():
            for index, (camera, batch) in enumerate(dm.fixed_indices_eval_dataloader):
                camera = camera.to(pipeline.device)
                rgb = model.get_outputs_for_camera(camera)["rgb"].float().clamp(0, 1)
                gt = batch["image"].to(rgb)
                source_index = int(batch.get("image_idx", index))
                source = Path(validation_names[source_index])
                canonical = torch.from_numpy(np.asarray(Image.open(source).convert("RGB")).copy()).to(rgb) / 255
                if gt.shape != canonical.shape or not torch.allclose(gt, canonical, atol=1e-7, rtol=0):
                    raise RuntimeError("Validation GT differs from canonical source")
                a, b = rgb.permute(2, 0, 1)[None], gt.permute(2, 0, 1)[None]
                metric.reset()
                row = dict(image_stem=source.stem, source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
                           psnr=float(peak_signal_noise_ratio(a, b, data_range=1.)),
                           ssim=float(structural_similarity_index_measure(a, b, data_range=1.)),
                           lpips=float(metric(a, b)))
                for prefix, value in (("gt", gt), ("pred", rgb)):
                    image = (value.cpu().numpy() * 255).round().astype(np.uint8)
                    path = pairs / f"{prefix}_{source.stem}.png"
                    Image.fromarray(image).save(path)
                    row["ground_truth_sha256" if prefix == "gt" else "prediction_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
                rows.append(row)
        save(out / label / "metrics.json", dict(split="validation", num_images=len(rows), per_image=rows,
             aggregate={k:float(np.mean([row[k] for row in rows])) for k in ("psnr", "ssim", "lpips")}))

    if not args.canary:
        validation("base_validation")
    log = []
    torch.cuda.reset_peak_memory_stats()
    start = time.monotonic()
    for step in range(30000, 30000 + args.steps):
        trainer.step = step
        pipeline.train()
        for cb in trainer.callbacks:
            cb.run_callback_at_location(step, location=TrainingCallbackLocation.BEFORE_TRAIN_ITERATION)
        loss, loss_dict, metrics = trainer.train_iteration(step)
        for cb in trainer.callbacks:
            cb.run_callback_at_location(step, location=TrainingCallbackLocation.AFTER_TRAIN_ITERATION)
        if not torch.isfinite(loss):
            raise FloatingPointError("Nonfinite training loss")
        row = dict(step=step, image=current["image"], loss=float(loss),
                   gaussians=int(model.num_points),
                   losses={k:float(v) for k,v in loss_dict.items()},
                   guidance={k:float(v) for k,v in getattr(model, "_guidance_diagnostics", {}).items()})
        if "capped_feature_rgb_gradient_norm" in row["guidance"]:
            g = row["guidance"]
            if g["capped_feature_rgb_gradient_norm"] > .10001 * g["photo_rgb_gradient_norm"] + 1e-8:
                raise RuntimeError("Feature gradient budget failed")
        log.append(row)
        if args.canary or (step - 30000) % 20 == 0:
            print(json.dumps(row), flush=True)
        if not density_mode and model.num_points != gaussians:
            raise RuntimeError("Fixed-topology continuation changed the primitive count")
        if density_mode and model.num_points > spec["density_budget"]:
            raise RuntimeError("Allocation exceeded its declared primitive budget")
    torch.cuda.synchronize()
    # These frozen, externally loaded teachers must not inflate scene checkpoints.
    teachers = {k:model._modules.pop(k) for k in ("_vggt", "_wd_metric") if k in model._modules}
    try:
        trainer.save_checkpoint(30000 + args.steps - 1)
    finally:
        model._modules.update(teachers)
    save(out / "training.json", dict(arm=args.arm, canary=args.canary, steps=args.steps,
         seconds=time.monotonic()-start, source_checkpoint=spec["checkpoint"],
         gaussians=gaussians, rebound_optimizer_groups=rebound,
         final_gaussians=int(model.num_points), density_refinement=density_mode,
         density_budget=spec.get("density_budget"),
         learning_rate_factor=spec.get("learning_rate_factor", 1.),
         guide_cache_audit=guide_audit,
         optimizer_before=before, optimizer_after=optimizer_snapshot(trainer.optimizers),
         residual_actual_layers=getattr(model, "_residual_layer_indices", None),
         train_images=train_names, validation_images=validation_names,
         reporting_test_evaluator_loaded=False, reporting_test_scored=False,
         train_validation_overlap=len(training_stems & expected_val),
         train_reporting_overlap=len(training_stems & reporting_names),
         peak_cuda_bytes=torch.cuda.max_memory_allocated(), log=log))
    if not args.canary:
        validation("final_validation")
    print("COMPLETE", args.arm, flush=True)


if __name__ == "__main__":
    main()
