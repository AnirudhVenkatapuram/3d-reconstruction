"""Isolated, auditable adapter for the genuine-attention recreation ablation.

This adapter derives the already-tested original-component runner without
editing that source or any model implementation. Only map/flag routing, the
declared seed, and symmetric logging change. All first-stage arms use beta=0.
"""
from pathlib import Path
import argparse
import hashlib
import importlib.util
import json


ARMS = {
    "native": dict(weighted=False, density=0., beta=0., native=True, map_kind="attention"),
    "disabled": dict(weighted=False, density=0., beta=0., native=False, map_kind="attention"),
    "magnitude_adc": dict(weighted=False, density=.25, beta=0., native=False, map_kind="magnitude"),
    "attention_adc": dict(weighted=False, density=.25, beta=0., native=False, map_kind="attention"),
    "shifted_attention_adc": dict(weighted=False, density=.25, beta=0., native=False, map_kind="shuffled_attention"),
    "attention_l1": dict(weighted=True, density=0., beta=0., native=False, map_kind="attention", saliency_l1_lambda=.25),
    "attention_adc_l1": dict(weighted=True, density=.25, beta=0., native=False, map_kind="attention", saliency_l1_lambda=.25),
    "error_adc": dict(weighted=False, density=.25, beta=0., native=False, map_kind="attention", priority_mode="error_only"),
    "attention_error_adc": dict(weighted=False, density=.25, beta=0., native=False, map_kind="attention", priority_mode="attention_error"),
    "shifted_attention_error_adc": dict(weighted=False, density=.25, beta=0., native=False, map_kind="shuffled_attention", priority_mode="attention_error"),
}


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path, value):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(value, indent=2) + "\n")


def validate_cache(pack, cache):
    """Validate a four-view, training-only, saliency-only cache for all100 images."""
    import numpy as np
    pack, cache = Path(pack), Path(cache)
    data = read(pack / "transforms.json")
    expected = {Path(name).stem for name in data["train_filenames"]}
    provenance = read(cache / "provenance.json")
    protocol = provenance.get("protocol", "reconstruction")
    if protocol not in {"reconstruction", "heldout"}:
        raise RuntimeError("Unknown attention exposure protocol")
    observed = protocol == "reconstruction"
    capture = provenance.get("capture", "t02")
    if capture not in {"t02", "t04"}:
        raise RuntimeError("Unknown canonical capture")
    if provenance.get("evaluation_images_intentionally_in_training", observed) != observed:
        raise RuntimeError("Cache exposure declaration contradicts its protocol")
    required = (100 if observed else 85) if capture == "t02" else (300 if observed else 255)
    if len(expected) != required or len(data["train_filenames"]) != required:
        raise RuntimeError(f"Attention experiment requires {required} {capture} training images")
    targets = set(data["val_filenames"] + data["test_filenames"])
    if observed and not targets <= set(data["train_filenames"]):
        raise RuntimeError("Recreation requires validation and reporting targets in training")
    if not observed and targets & set(data["train_filenames"]):
        raise RuntimeError("Held-out target RGB must be absent from teacher/student training")
    nv, nt = (5, 10) if capture == "t02" else (15, 30)
    if len(data["val_filenames"]) != nv or len(data["test_filenames"]) != nt:
        raise RuntimeError("Unexpected canonical validation/reporting target counts")
    index = read(cache / "index.json")
    entries = index.get("entries", [])
    actual = [entry["stem"] for entry in entries]
    if index.get("version") != "1" or len(actual) != len(set(actual)) or set(actual) != expected:
        raise RuntimeError("Guide cache must contain exactly the unique training stems")
    if (not provenance.get("train_only") or provenance.get("single_image_context") is not False or
            set(provenance.get("input_sha256", {})) != set(data["train_filenames"])):
        raise RuntimeError("Guide cache must declare training-only multiview provenance")
    if provenance.get("transforms_sha256") != sha(pack / "transforms.json"):
        raise RuntimeError("Guide cache uses a different camera/split pack")
    if provenance.get("image_size") != 518 or provenance.get("patch_size", 14) != 14:
        raise RuntimeError("Attention cache must use the declared518/14 preprocessing")
    contexts = provenance.get("context_membership", {})
    if set(contexts) != expected:
        raise RuntimeError("Every image needs declared multiview context membership")
    for stem, context in contexts.items():
        if len(context) != 4 or len(set(context)) != 4 or stem not in context or not set(context) <= expected:
            raise RuntimeError("Each attention context must contain the target and three other training views")
    for name, digest in provenance["input_sha256"].items():
        if sha(pack / name) != digest:
            raise RuntimeError("Canonical training pixels changed: " + name)
    cache_hashes = provenance.get("cache_sha256", {})
    expected_files = {entry["npz"] for entry in entries} | {"index.json"}
    if set(cache_hashes) != expected_files:
        raise RuntimeError("Cache provenance must pin every indexed NPZ and the index")
    for name, digest in cache_hashes.items():
        if sha(cache / name) != digest:
            raise RuntimeError("Guide cache changed: " + name)
    map_statistics = []
    for entry in entries:
        if (entry["image_h"], entry["image_w"], entry["patch_size"]) != (518, 518, 14):
            raise RuntimeError("Unexpected guide dimensions")
        with np.load(cache / entry["npz"]) as item:
            # No semantic/token arrays are needed: beta=0 uses load_saliency only.
            values = np.asarray(item["saliency"], dtype=np.float32)
        if values.shape != (518, 518) or not np.isfinite(values).all() or values.min() < 0 or values.max() > 1:
            raise RuntimeError("Guide must be finite518×518 in[0,1]: " + entry["stem"])
        map_statistics.append(dict(stem=entry["stem"], mean=float(values.mean()), std=float(values.std()),
                                   minimum=float(values.min()), maximum=float(values.max())))
    return dict(training_stems=sorted(expected), training_only=True, single_image_context=False,
                context_size=4, context_membership=contexts, map_statistics=map_statistics,
                provenance_sha256=sha(cache / "provenance.json"), index_sha256=sha(cache / "index.json"),
                capture=capture, protocol=protocol, validation_reporting_intentionally_in_training=observed,
                teacher_live_during_training=False)


def derive_source(parent_text):
    """Keep the validated numerical instrumentation; adapt only declared routing."""
    edits = [
        ('cache_audit = validate_cache(spec["pack"], spec["feature_cache_dir"])',
         'cache_audit = validate_cache(spec["pack"], spec["feature_cache_dirs"][arm])'),
        ('knobs = ARMS[arm]', 'knobs = spec["arms"][arm]'),
        ('config.saliency_l1_lambda = 1.', 'config.saliency_l1_lambda = knobs.get("saliency_l1_lambda", 1.)'),
        ('config.feature_cache_dir = spec["feature_cache_dir"] if arm != "disabled" else None',
         'config.feature_cache_dir = spec["feature_cache_dirs"][arm] if arm != "disabled" else None'),
        ('"--track", spec["protocol"], "--pose-source", "wriva", "--seed", "42", "--iterations", str(iterations),',
         '"--track", spec["protocol"], "--pose-source", "wriva", "--seed", str(spec["training_seed"]), "--iterations", str(iterations),'),
        ('iterations = spec["canary_steps"] if canary else 30000',
         'iterations = spec["canary_steps"] if canary else spec["full_steps"]'),
        ('Gaussian initialization differs from native seed42', 'Gaussian initialization differs from declared native seed'),
        ('holder = {}', '''holder = {}
    stats["priority_audit"] = dict(active_steps=0, zero_priority_steps=0, map_sizes=[], samples=[],
        native_rgb_loss_unchanged=True, actual_training_gt=True, gradient_detached=True)'''),
        ('model, dm = self.pipeline.model, self.pipeline.datamanager',
         '''model, dm = self.pipeline.model, self.pipeline.datamanager
        original_next_train = dm.next_train
        def traced_next_train(step):
            camera, batch = original_next_train(step)
            holder["camera_index"] = int(camera.metadata["cam_idx"])
            return camera, batch
        dm.next_train = traced_next_train'''),
        ('result = original_iteration(self, step)',
         '''result = original_iteration(self, step)
        with (output/"training_trace.jsonl").open("a") as trace:
            trace.write(json.dumps(dict(step=step, loss=float(result[0]),
                losses={key:float(value) for key,value in result[1].items()},
                count=int(self.pipeline.model.num_points), camera_index=holder.get("camera_index")))+"\\n")'''),
        ('value = get_loss(outputs, batch, metrics_dict)',
         '''value = get_loss(outputs, batch, metrics_dict)
            if knobs.get("priority_mode"):
                from fsgr.research.attention_priority import attention_error_priority
                guide = model._last_guide
                if guide is None:
                    raise RuntimeError("Dynamic priority missed the static training-image attention map")
                with torch.no_grad():
                    priority_gt = model.composite_with_background(model.get_gt_img(batch["image"]), outputs["background"])
                    priority_rgb = outputs["rgb"].detach()
                    if "mask" in batch:
                        priority_mask = model._downscale_if_required(batch["mask"]).to(priority_rgb)
                        priority_gt = priority_gt * priority_mask
                        priority_rgb = priority_rgb * priority_mask
                    priority, diagnostics = attention_error_priority(guide.saliency, priority_rgb,
                        priority_gt.detach(), mode=knobs["priority_mode"], patch_grid=(37,37))
                if priority.requires_grad or priority.shape != priority_rgb.shape[:2]:
                    raise RuntimeError("Dynamic priority must be detached and aligned with the actual RGB render")
                if not torch.isfinite(priority).all():
                    raise FloatingPointError("Nonfinite dynamic attention/error priority")
                minimum, maximum = float(priority.min()), float(priority.max())
                if minimum < 0 or maximum > 1:
                    raise RuntimeError("Dynamic priority is outside[0,1]")
                model.info["saliency_map"] = priority.detach()
                priority_audit = stats["priority_audit"]
                priority_audit["active_steps"] += 1
                priority_audit["zero_priority_steps"] += int(maximum == 0)
                if list(priority.shape) not in priority_audit["map_sizes"]:
                    priority_audit["map_sizes"].append(list(priority.shape))
                if model.step in [0,100,500,600,1000,14999,29999]:
                    priority_audit["samples"].append(dict(step=model.step, mode=knobs["priority_mode"],
                        shape=list(priority.shape), minimum=minimum, maximum=maximum,
                        mean=float(priority.mean()), std=float(priority.std()), diagnostics=diagnostics))'''),
    ]
    text = parent_text
    for old, new in edits:
        if text.count(old) != 1:
            raise RuntimeError("Derived source replacement is not unique: " + old)
        text = text.replace(old, new)
    return text, edits


def run(case, arm, canary=False):
    spec = read(case / "spec.json")
    if arm not in ARMS or spec["arms"][arm] != ARMS[arm]:
        raise RuntimeError("Undeclared attention arm")
    if any(knobs["beta"] != 0 for knobs in spec["arms"].values()):
        raise RuntimeError("First attention ablation must not introduce perceptual loss")
    path = case / "source/scripts/run_attention_components_derived.py"
    if sha(path) != spec["source_sha256"]["scripts/run_attention_components_derived.py"]:
        raise RuntimeError("Frozen derived runner changed")
    loader = importlib.util.spec_from_file_location("_attention_component_runtime", path)
    module = importlib.util.module_from_spec(loader)
    loader.loader.exec_module(module)
    module.validate_cache = validate_cache
    module.run(case, arm, canary)
    audit = read(case / (("canary_" if canary else "") + arm) / "component_audit.json")
    expected_active = audit["iterations"] if ARMS[arm].get("priority_mode") else 0
    if audit["statistics"]["priority_audit"]["active_steps"] != expected_active:
        raise RuntimeError("Dynamic priority did not run on every declared training update")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--arm", choices=list(ARMS), required=True)
    parser.add_argument("--canary", action="store_true")
    args = parser.parse_args()
    run(args.run_dir.resolve(), args.arm, args.canary)
