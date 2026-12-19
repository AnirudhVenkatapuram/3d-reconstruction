"""Native-from-scratch original FSGR components with explicit numerical canaries.

This runner instruments frozen model/native sources without editing them. The
shared 5M resource guard aborts a run; it never caps candidates or prunes points.
"""
from pathlib import Path
import argparse
import copy
import hashlib
import json
import pickle
import random
import runpy
import sys
import time

ARMS = {
    "native": dict(weighted=False, density=0., beta=0., native=True),
    "disabled": dict(weighted=False, density=0., beta=0., native=False),
    "sal_l1": dict(weighted=True, density=0., beta=0., native=False),
    "sal_adc": dict(weighted=False, density=2., beta=0., native=False),
    "feature": dict(weighted=False, density=0., beta=.1, native=False),
    "full": dict(weighted=True, density=2., beta=.1, native=False),
}
CHEAP = ("native", "disabled", "sal_l1", "sal_adc")
CEILING = 5_000_000


class ResourceStop(RuntimeError):
    pass


def check_growth(current, selected, ceiling=CEILING):
    """Both native duplicate and two-child split increase population by selected."""
    requested = current + selected
    if requested > ceiling:
        raise ResourceStop(f"Requested Gaussian count {requested} exceeds shared resource stop {ceiling}")
    return requested


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path, data):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(data, indent=2) + "\n")


def validate_cache(pack, cache):
    """Reject extra/missing teacher images and mismatched preprocessing provenance."""
    pack, cache = Path(pack), Path(cache)
    data = json.loads((pack/"transforms.json").read_text())
    provenance = json.loads((cache/"provenance.json").read_text())
    expected = {Path(name).stem for name in data["train_filenames"]}
    index = json.loads((cache/"index.json").read_text())
    actual = [entry["stem"] for entry in index["entries"]]
    if len(actual) != len(set(actual)) or set(actual) != expected:
        raise RuntimeError("Teacher cache must contain exactly the training stems")
    if (not provenance.get("train_only") or not provenance.get("single_image_context") or
            set(provenance["input_sha256"]) != set(data["train_filenames"])):
        raise RuntimeError("Original-component cache must have training-only single-image provenance")
    if sha(pack/"transforms.json") != provenance["transforms_sha256"]:
        raise RuntimeError("Teacher cache uses a different camera/split pack")
    if provenance.get("image_size") != 518 or provenance.get("original_layer_indices_retained") != list(range(24)):
        raise RuntimeError("Teacher preprocessing/layer provenance differs")
    for entry in index["entries"]:
        if entry["image_h"] != 518 or entry["image_w"] != 518:
            raise RuntimeError("Teacher cache must retain the default518 grid")
    for name, digest in provenance["input_sha256"].items():
        if sha(pack/name) != digest:
            raise RuntimeError("Teacher training pixels changed")
    for name, digest in provenance["cache_sha256"].items():
        if sha(cache/name) != digest:
            raise RuntimeError("Teacher cache changed: " + name)
    return dict(training_stems=sorted(expected), training_only=True, single_image_context=True,
        provenance_sha256=sha(cache/"provenance.json"), index_sha256=sha(cache/"index.json"),
        targets="Actual detached training GT through matched live resize/mask/background; cached tokens are not targets")


def run(case, arm, canary=False):
    spec = json.loads((case/"spec.json").read_text())
    source = case/"source"
    for name, digest in spec["source_sha256"].items():
        if sha(source/name) != digest:
            raise RuntimeError("Frozen component source changed: " + name)
    for name, digest in spec["input_sha256"].items():
        if sha(name) != digest:
            raise RuntimeError("Component input changed: " + name)
    cache_audit = validate_cache(spec["pack"], spec["feature_cache_dir"])
    output = case/(("canary_" if canary else "") + arm)
    if output.exists():
        raise RuntimeError("Preserve existing attempt: " + str(output))
    import numpy as np
    import torch
    from nerfstudio.configs.method_configs import method_configs
    from nerfstudio.models.splatfacto import SplatfactoModel
    from nerfstudio.engine.trainer import Trainer
    import nerfstudio.scripts.train as train_module
    import gsplat.strategy.ops as operations
    import gsplat.strategy.default as default_strategy
    from fsgr.config import FsgrModelConfig
    from fsgr.model import FsgrModel
    from fsgr.losses import perceptual_vggt
    import fsgr
    if not Path(fsgr.__file__).resolve().is_relative_to((source/"python/fsgr").resolve()):
        raise RuntimeError("Unexpected FSGR import path")
    if not torch.cuda.is_available() or torch.cuda.get_device_name() != "NVIDIA RTX A6000":
        raise RuntimeError("Canonical components require an allocated NVIDIA RTX A6000")
    knobs = ARMS[arm]
    native = method_configs["splatfacto"]
    shared_fields = list(vars(native.pipeline.model))
    if not knobs["native"]:
        config = FsgrModelConfig()
        for key, value in vars(native.pipeline.model).items():
            if key != "_target":
                setattr(config, key, copy.deepcopy(value))
        config.guidance_mode = "activation"
        config.alpha = 1.
        config.beta = knobs["beta"]
        config.saliency_weighted_l1 = knobs["weighted"]
        config.saliency_l1_lambda = 1.
        config.normalize_saliency_weights = True
        config.densify_saliency_lambda = knobs["density"]
        config.max_gaussians = 0  # Resource abort is not an algorithmic growth cap.
        config.enable_perceptual_loss = knobs["beta"] > 0
        config.perceptual_target_source = "matched_gt"
        config.perceptual_token_layer = -1
        config.perceptual_render_size = 518
        config.perceptual_every_n_steps = 1
        config.perceptual_gradient_checkpointing = True
        config.feature_cache_dir = spec["feature_cache_dir"] if arm != "disabled" else None
        config.vggt_checkpoint = spec["vggt_checkpoint"]
        config.vggt_path = str(source/"python")
        config.reconstruction_objective = "stock"
        native.pipeline.model = config
    native.pipeline.model.output_depth_during_training = False
    reference = json.loads(Path(spec["reference_initialization"]).read_text())
    stats = dict(steps=0, feature_active_steps=0, peak_count=50000, growth_operations=[], refinement_events=[],
        teacher_rng_unchanged=None, teacher_frozen=None, rgb_path_audit=None,
        feature_gradient_audit=None, matched_gt_audit=None, samples=[], last_checkpoint=None)
    holder = {}

    def digest(value):
        return hashlib.sha256(pickle.dumps(value, protocol=4)).hexdigest()

    def rng_snapshot():
        return dict(python=random.getstate(), numpy=np.random.get_state(), cpu=torch.get_rng_state().clone(),
                    cuda=[state.clone() for state in torch.cuda.get_rng_state_all()])

    def restore_rng(state):
        random.setstate(state["python"])
        np.random.set_state(state["numpy"])
        torch.set_rng_state(state["cpu"])
        torch.cuda.set_rng_state_all(state["cuda"])

    def rng_hashes(state):
        return dict(python=digest(state["python"]), numpy=digest(state["numpy"]),
            cpu=hashlib.sha256(state["cpu"].cpu().numpy().tobytes()).hexdigest(),
            cuda=[hashlib.sha256(value.cpu().numpy().tobytes()).hexdigest() for value in state["cuda"]])

    original_populate = SplatfactoModel.populate_modules

    def populate(self):
        original_populate(self)
        hashes = {key:hashlib.sha256(value.detach().cpu().numpy().tobytes()).hexdigest()
                  for key, value in self.gauss_params.items()}
        if hashes != reference["parameters_sha256"] or int(self.num_points) != 50000:
            raise RuntimeError("Gaussian initialization differs from native seed42")
        holder["model"] = self

    SplatfactoModel.populate_modules = populate
    for name in ["duplicate", "split"]:
        original = getattr(operations, name)

        def guarded(*args, _original=original, _name=name, **kwargs):
            params = kwargs.get("params", args[0] if args else None)
            mask = kwargs.get("mask", args[3] if len(args) > 3 else None)
            before, selected = len(params["means"]), int(mask.sum())
            record = dict(step=holder["model"].step, operation=_name, before=before,
                          selected=selected, requested=before+selected)
            try:
                check_growth(before, selected)
            except ResourceStop:
                stats["resource_trigger"] = record
                raise
            _original(*args, **kwargs)
            stats["peak_count"] = max(stats["peak_count"], len(params["means"]))
            stats["growth_operations"].append(record)

        setattr(operations, name, guarded)
        setattr(default_strategy, name, guarded)

    original_save = Trainer.save_checkpoint

    def save_checkpoint(self, step):
        model = self.pipeline.model
        teachers = {key:model._modules.pop(key) for key in ["_vggt", "_wd_metric"] if key in model._modules}
        try:
            original_save(self, step)
            stats["last_checkpoint"] = str(self.checkpoint_dir/f"step-{step:09d}.ckpt")
        finally:
            model._modules.update(teachers)

    Trainer.save_checkpoint = save_checkpoint
    original_iteration = Trainer.train_iteration

    def iteration(self, step):
        started = time.monotonic()
        result = original_iteration(self, step)
        model = self.pipeline.model
        if not torch.isfinite(result[0]):
            raise FloatingPointError("Nonfinite canonical training objective")
        if step == 0:
            projected = model.info["means2d"].absgrad
            if projected is None or not torch.isfinite(projected).all():
                raise FloatingPointError("Native projected absgrad is missing/nonfinite")
            stats["native_absgrad_norm_step0"] = float(projected.norm())
        if canary or step < 3 or step % 100 == 0 or step == 29999:
            for name, value in model.gauss_params.items():
                if not torch.isfinite(value).all() or (value.grad is not None and not torch.isfinite(value.grad).all()):
                    raise FloatingPointError("Nonfinite Gaussian parameter/gradient: " + name)
        stats["steps"] += 1
        if step in [0, 100, 500, 600, 1000, 14999, 29999]:
            stats["samples"].append(dict(step=step, loss=float(result[0]),
                losses={key:float(value) for key,value in result[1].items()}, count=int(model.num_points),
                iteration_seconds=time.monotonic()-started,
                peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                gradient_norms={key:None if value.grad is None else float(value.grad.norm())
                                for key,value in model.gauss_params.items()}))
        return result

    Trainer.train_iteration = iteration
    original_train = Trainer.train
    native_outputs = SplatfactoModel.get_outputs

    def train(self):
        holder["trainer"] = self
        model, dm = self.pipeline.model, self.pipeline.datamanager
        data = json.loads((Path(spec["pack"])/"transforms.json").read_text())
        frames = {Path(frame["file_path"]).stem:dict(data, **frame) for frame in data["frames"]}
        stems = [Path(path).stem for path in dm.train_dataset.image_filenames]
        if set(stems) != set(cache_audit["training_stems"]):
            raise RuntimeError("Student and teacher training sets differ")
        expected = np.array([frames[stem]["transform_matrix"] for stem in stems])[:, :3, :4]
        actual = dm.train_dataset.cameras.camera_to_worlds.detach().cpu().numpy()
        pose_error = float(np.max(np.abs(actual-expected)))
        if pose_error > 1e-6:
            raise RuntimeError("Student WRIVA coordinates changed")
        if not knobs["native"] and arm != "disabled" and set(model._idx_to_stem.values()) != set(stems):
            raise RuntimeError("Guide lookup cannot cover every training camera")
        initial = dict(gaussian_parameters_sha256=reference["parameters_sha256"],
            rng=rng_hashes(rng_snapshot()), training_stems=stems,
            sampler_state=digest(dm.random_generator.getstate()), sampler_queue=list(dm.train_unseen_cameras),
            optimizer_empty=all(not optimizer.state for optimizer in self.optimizers.optimizers.values()),
            learning_rates={key:[group["lr"] for group in optimizer.param_groups]
                            for key,optimizer in self.optimizers.optimizers.items()},
            scheduler_state={key:scheduler.state_dict() for key,scheduler in self.optimizers.schedulers.items()},
            scaler_state=self.grad_scaler.state_dict(),
            native_strategy_state={key:model.strategy_state.get(key) for key in ["scene_scale", "grad2d", "count", "radii"]},
            native_model_fields={key:repr(getattr(model.config,key)) for key in shared_fields if key != "_target"})
        if not initial["optimizer_empty"]:
            raise RuntimeError("From-scratch optimizers unexpectedly have moments")
        write(output/"initial_state_audit.json", initial)
        stats["pose_max_absolute_error"] = pose_error
        original_grow = model.strategy._grow_gs

        def grow(*args, **kwargs):
            before = int(model.num_points)
            result = original_grow(*args, **kwargs)
            stats["refinement_events"].append(dict(step=model.step, before=before,
                after=int(model.num_points), duplicated=int(result[0]), split=int(result[1])))
            return result

        model.strategy._grow_gs = grow
        current = {}
        get_outputs = model.get_outputs

        def outputs(camera):
            value = get_outputs(camera)
            current["outputs"] = value
            if model.step == 0:
                saved_info, state = model.info, rng_snapshot()
                reference_outputs = native_outputs(model, copy.deepcopy(camera))
                difference = float((value["rgb"]-reference_outputs["rgb"]).detach().abs().max())
                model.info = saved_info
                restore_rng(state)
                if difference != 0:
                    raise RuntimeError("Original FSGR RGB path differs from native forward")
                stats["rgb_path_audit"] = dict(max_absolute=difference, original_adc_graph_restored=True)
                del reference_outputs
            if not knobs["native"] and arm != "disabled" and model._last_guide is None:
                raise RuntimeError("Original component silently missed a training guide")
            return value

        model.get_outputs = outputs
        if knobs["beta"]:
            original_loader = model._maybe_load_vggt

            def load_teacher():
                if model._vggt is not None:
                    return original_loader()
                before = rng_snapshot()
                try:
                    teacher = original_loader()
                    stats["teacher_unprotected_rng_changed"] = rng_hashes(before) != rng_hashes(rng_snapshot())
                finally:
                    restore_rng(before)
                stats["teacher_rng_unchanged"] = rng_hashes(before) == rng_hashes(rng_snapshot())
                stats["teacher_frozen"] = all(not parameter.requires_grad and parameter.grad is None
                                               for parameter in teacher.parameters())
                if not stats["teacher_rng_unchanged"] or not stats["teacher_frozen"]:
                    raise RuntimeError("Teacher RNG/freeze isolation failed")
                return teacher

            model._maybe_load_vggt = load_teacher
            original_tokens = model._render_perceptual_tokens

            def tokens(image):
                value = original_tokens(image)
                if not torch.is_grad_enabled():
                    current["gt_image"] = image.detach()
                    current["gt_tokens"] = value.detach()
                elif not value.requires_grad:
                    raise RuntimeError("Rendered teacher features are detached")
                return value

            model._render_perceptual_tokens = tokens
        get_loss = model.get_loss_dict

        def losses(outputs, batch, metrics_dict=None):
            value = get_loss(outputs, batch, metrics_dict)
            if knobs["beta"]:
                feature = value.get("perceptual_vggt")
                if feature is None or not feature.requires_grad or not torch.isfinite(feature):
                    raise FloatingPointError("Active original perceptual objective is absent/nonfinite")
                stats["feature_active_steps"] += 1
                if stats["feature_gradient_audit"] is None:
                    rgb = outputs["rgb"]
                    gf = torch.autograd.grad(feature, rgb, retain_graph=True)[0]
                    gp = torch.autograd.grad(value["main_loss"], rgb, retain_graph=True)[0]
                    if not torch.isfinite(gf).all() or not float(gf.norm()):
                        raise FloatingPointError("Perceptual RGB input gradient is zero/nonfinite")
                    if model.info["means2d"].grad is not None:
                        raise RuntimeError("RGB-only gradient diagnostic reached native ADC graph")
                    stats["feature_gradient_audit"] = dict(beta=knobs["beta"], feature_norm=float(gf.norm()),
                        photo_norm=float(gp.norm()), ratio=float(gf.norm()/gp.norm().clamp_min(1e-20)),
                        finite=True, native_projection_untouched=True, gradient_budget_applied=False)
                    gt = model.composite_with_background(model.get_gt_img(batch["image"]), outputs["background"])
                    if "mask" in batch:
                        gt = gt*model._downscale_if_required(batch["mask"]).to(gt)
                    if not torch.equal(gt, current["gt_image"]):
                        raise RuntimeError("Feature target does not match actual training GT preprocessing")
                    first = current["gt_tokens"]
                    with torch.no_grad():
                        again = model._render_perceptual_tokens(gt)
                        floor = float(perceptual_vggt(first, again))
                    if not math_isfinite(floor) or abs(floor) > 1e-6:
                        raise RuntimeError("Matched-GT self feature floor failed")
                    stats["matched_gt_audit"] = dict(gt_self_feature_floor=floor, exact_training_gt=True,
                        cached_original_image_tokens_used_as_targets=False, token_layer=-1, render_size=518,
                        token_shape=list(first.shape), no_grad_gt=True)
                    del gf, gp
            return value

        model.get_loss_dict = losses
        original_train(self)
        if knobs["beta"] and any(parameter.requires_grad or parameter.grad is not None for parameter in model._vggt.parameters()):
            raise RuntimeError("Teacher weights received training gradients")

    Trainer.train = train
    original_main = train_module.main

    def main_config(config):
        config.steps_per_save = 100 if canary else 1000
        return original_main(config)

    train_module.main = main_config
    iterations = spec["canary_steps"] if canary else 30000
    started = time.monotonic()
    runner = source/"scripts/paper1_v2_run.py"
    sys.argv = [str(runner), "--pack", spec["pack"], "--output", str(output), "--renderer", "splatfacto",
        "--track", spec["protocol"], "--pose-source", "wriva", "--seed", "42", "--iterations", str(iterations),
        "--execute", "--skip-eval"]
    try:
        runpy.run_path(str(runner), run_name="__main__")
        model = holder["model"]
        if stats["steps"] != iterations or not stats["refinement_events"] or stats["rgb_path_audit"] is None:
            raise RuntimeError("Canonical canary did not exercise actual native refinement/RGB audit")
        if knobs["beta"] and (stats["feature_active_steps"] != iterations or stats["matched_gt_audit"] is None):
            raise RuntimeError("Canonical canary silently skipped perceptual steps")
        audit = dict(status="passed", arm=arm, canary=canary, iterations=iterations, settings=knobs,
            gpu=torch.cuda.get_device_name(), seconds=time.monotonic()-started,
            peak_allocated_bytes=torch.cuda.max_memory_allocated(), final_gaussians=int(model.num_points),
            statistics=stats, teacher_cache=cache_audit, native_initialization_identical=True,
            resource_stop=CEILING, resource_scope="Final population after each duplicate/split; temporary split buffers are not bounded",
            temporary_split_allocation_bounded=False, algorithmic_point_cap=False, reporting_test_scored=False,
            validation_scored=False, source_sha256=spec["source_sha256"])
        write(output/"component_audit.json", audit)
        print("CANONICAL_COMPONENT_COMPLETE", arm, flush=True)
    except BaseException as error:
        resource = isinstance(error, (ResourceStop, torch.cuda.OutOfMemoryError))
        write(output/("RESOURCE_FAILURE.json" if resource else "EXECUTION_FAILURE.json"),
            dict(status="resource_failure" if resource else "execution_failure", error=repr(error),
                 arm=arm, canary=canary, resource_stop=CEILING, no_pruning_or_resume=True,
                 statistics=stats, seconds=time.monotonic()-started,
                 last_saved_artifact=stats["last_checkpoint"], initialization_preserved=(output/"initialization.json").exists()))
        raise


def math_isfinite(value):
    import math
    return math.isfinite(value)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--arm", choices=list(ARMS), required=True)
    parser.add_argument("--canary", action="store_true")
    args = parser.parse_args()
    run(args.run_dir.resolve(), args.arm, args.canary)
