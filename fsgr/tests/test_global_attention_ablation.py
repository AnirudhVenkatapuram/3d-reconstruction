"""Data-isolation and controlled-runner checks for phase1 attention ablation."""
from pathlib import Path
import ast
import copy
import importlib.util
import json
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))
from run_global_attention_ablation import ARMS, derive_source, sha, validate_cache
from submit_global_attention_ablation import validate_manifest


def save(path, value):
    path.write_text(json.dumps(value))


@pytest.fixture
def study(tmp_path):
    pack = tmp_path / "pack"
    pack.mkdir()
    names = [f"image_{i:06d}.png" for i in range(1, 101)]
    stems = [Path(name).stem for name in names]
    data = dict(train_filenames=names, val_filenames=names[:5], test_filenames=names[5:15])
    for name in names:
        (pack / name).write_bytes(name.encode())
    save(pack / "transforms.json", data)
    contexts = {stem: [stems[(i + j) % 100] for j in range(4)] for i, stem in enumerate(stems)}
    shared = tmp_path / "shared_map.npz"
    np.savez_compressed(shared, saliency=np.full((518, 518), .5, dtype=np.float16))
    maps = {}
    for kind in ["magnitude", "attention", "shuffled_attention"]:
        cache = tmp_path / kind
        cache.mkdir()
        entries = []
        for stem in stems:
            (cache / f"{stem}.npz").symlink_to(shared)
            entries.append(dict(stem=stem, npz=f"{stem}.npz", image_h=518, image_w=518, patch_size=14))
        save(cache / "index.json", dict(version="1", entries=entries))
        provenance = dict(train_only=True, single_image_context=False, image_size=518, patch_size=14,
            transforms_sha256=sha(pack / "transforms.json"), context_membership=copy.deepcopy(contexts),
            original_layer_indices_retained=[0, 23],
            input_sha256={name: sha(pack / name) for name in names},
            cache_sha256={entry["npz"]: sha(cache / entry["npz"]) for entry in entries})
        provenance["cache_sha256"]["index.json"] = sha(cache / "index.json")
        save(cache / "provenance.json", provenance)
        maps[kind] = dict(path=str(cache), provenance_sha256=sha(cache / "provenance.json"))
    manifest = dict(version=1, pack=str(pack), training_stems=stems,
        transforms_sha256=sha(pack / "transforms.json"), maps=maps, context_membership=contexts,
        extraction_definition=dict(layer=-1, query="camera_only", heads="mean", source_query_views="all four",
                                   key_softmax="all keys incl special", context_size=4))
    path = tmp_path / "cache_manifest.json"
    save(path, manifest)
    return path, manifest


def test_four_view_saliency_only_cache_is_valid_for_observed_targets(study):
    _, manifest = study
    audit = validate_cache(manifest["pack"], manifest["maps"]["attention"]["path"])
    assert len(audit["training_stems"]) == 100
    assert audit["context_size"] == 4
    assert audit["validation_reporting_intentionally_in_training"]
    assert audit["single_image_context"] is False
    assert audit["teacher_live_during_training"] is False


@pytest.fixture
def heldout_study(study):
    path, manifest = study
    pack = Path(manifest["pack"])
    data = json.loads((pack / "transforms.json").read_text())
    data["train_filenames"] = data["train_filenames"][15:]
    save(pack / "transforms.json", data)
    names = data["train_filenames"]
    stems = [Path(n).stem for n in names]
    contexts = {stem: [stems[(i + j) % len(stems)] for j in range(4)] for i, stem in enumerate(stems)}
    manifest.update(protocol="heldout", evaluation_images_intentionally_in_training=False,
                    transforms_sha256=sha(pack / "transforms.json"), training_stems=stems,
                    context_membership=contexts)
    for item in manifest["maps"].values():
        cache = Path(item["path"])
        index = json.loads((cache / "index.json").read_text())
        for entry in index["entries"]:
            if entry["stem"] not in stems:
                (cache / entry["npz"]).unlink()
        index["entries"] = [e for e in index["entries"] if e["stem"] in stems]
        save(cache / "index.json", index)
        provenance = json.loads((cache / "provenance.json").read_text())
        provenance.update(protocol="heldout", evaluation_images_intentionally_in_training=False,
                          transforms_sha256=sha(pack / "transforms.json"), context_membership=contexts,
                          input_sha256={name: sha(pack / name) for name in names},
                          cache_sha256={e["npz"]: sha(cache / e["npz"]) for e in index["entries"]})
        provenance["cache_sha256"]["index.json"] = sha(cache / "index.json")
        save(cache / "provenance.json", provenance)
        item["provenance_sha256"] = sha(cache / "provenance.json")
    save(path, manifest)
    return path, manifest


def test_heldout_attention_cache_excludes_all_fifteen_targets(heldout_study):
    path, manifest = heldout_study
    _, audits = validate_manifest(path)
    for audit in audits.values():
        assert len(audit["training_stems"]) == 85
        assert audit["protocol"] == "heldout"
        assert not audit["validation_reporting_intentionally_in_training"]
        assert all(set(context) <= set(manifest["training_stems"])
                   for context in audit["context_membership"].values())


def test_heldout_rejects_student_target_rgb_leak(heldout_study):
    _, manifest = heldout_study
    pack = Path(manifest["pack"])
    data = json.loads((pack / "transforms.json").read_text())
    data["train_filenames"][0] = data["val_filenames"][0]
    save(pack / "transforms.json", data)
    with pytest.raises(RuntimeError, match="Held-out target RGB"):
        validate_cache(pack, manifest["maps"]["attention"]["path"])


def test_heldout_rejects_teacher_context_target_rgb_leak(heldout_study):
    _, manifest = heldout_study
    cache = Path(manifest["maps"]["attention"]["path"])
    provenance = json.loads((cache / "provenance.json").read_text())
    first = manifest["training_stems"][0]
    provenance["context_membership"][first][-1] = "image_000001"
    save(cache / "provenance.json", provenance)
    with pytest.raises(RuntimeError, match="three other training views"):
        validate_cache(manifest["pack"], cache)


def test_context_anchors_never_use_heldout_frames():
    from prepare_global_attention_cache import context_membership
    frames = []
    for i in range(100):
        frames.append(dict(file_path=f"image_{i:06d}.png", transform_matrix=[
            [1, 0, 0, i], [0, 1, 0, i % 7], [0, 0, 1, 0], [0, 0, 0, 1]]))
    training = [f["file_path"] for f in frames[15:]]
    contexts, anchors = context_membership(dict(frames=frames, train_filenames=training))
    stems = {Path(n).stem for n in training}
    assert set(contexts) == stems and set(anchors) <= stems
    assert all(len(c) == len(set(c)) == 4 and c[0] == stem and set(c) <= stems
               for stem, c in contexts.items())


def test_t04_cache_validates_255_training_and_excludes_45_targets(study):
    path, manifest = study
    pack = Path(manifest["pack"])
    names = [f"image_{i:06d}.png" for i in range(1, 301)]
    for name in names:
        (pack / name).write_bytes(name.encode())
    data = dict(train_filenames=names[45:], val_filenames=names[:15], test_filenames=names[15:45])
    save(pack / "transforms.json", data)
    stems = [Path(n).stem for n in data["train_filenames"]]
    contexts = {s: [stems[(i + j) % len(stems)] for j in range(4)] for i, s in enumerate(stems)}
    shared = pack.parent / "shared_map.npz"
    for item in manifest["maps"].values():
        cache = Path(item["path"])
        for old in cache.glob("*.npz"):
            old.unlink()
        entries = []
        for stem in stems:
            (cache / (stem + ".npz")).symlink_to(shared)
            entries.append(dict(stem=stem, npz=stem + ".npz", image_h=518, image_w=518, patch_size=14))
        save(cache / "index.json", dict(version="1", entries=entries))
        prov = json.loads((cache / "provenance.json").read_text())
        prov.update(capture="t04", protocol="heldout", evaluation_images_intentionally_in_training=False,
                    transforms_sha256=sha(pack / "transforms.json"), context_membership=contexts,
                    input_sha256={n: sha(pack / n) for n in data["train_filenames"]},
                    cache_sha256={e["npz"]: sha(cache / e["npz"]) for e in entries})
        prov["cache_sha256"]["index.json"] = sha(cache / "index.json")
        save(cache / "provenance.json", prov)
        item["provenance_sha256"] = sha(cache / "provenance.json")
    manifest.update(capture="t04", protocol="heldout", evaluation_images_intentionally_in_training=False,
                    training_stems=stems, context_membership=contexts,
                    transforms_sha256=sha(pack / "transforms.json"))
    save(path, manifest)
    _, audits = validate_manifest(path)
    assert all(a["capture"] == "t04" and len(a["training_stems"]) == 255
               and not a["validation_reporting_intentionally_in_training"] for a in audits.values())
    # Try contaminating the student input while preserving the declared count.
    data["train_filenames"][0] = data["val_filenames"][0]
    save(pack / "transforms.json", data)
    with pytest.raises(RuntimeError, match="Held-out target RGB"):
        validate_cache(pack, manifest["maps"]["attention"]["path"])


def test_targets_must_really_be_in_training(study):
    _, manifest = study
    pack = Path(manifest["pack"])
    data = json.loads((pack / "transforms.json").read_text())
    data["test_filenames"] = ["unobserved.png"] + data["test_filenames"][1:]
    save(pack / "transforms.json", data)
    with pytest.raises(RuntimeError, match="targets in training"):
        validate_cache(pack, manifest["maps"]["attention"]["path"])


def test_undeclared_teacher_context_is_rejected(study):
    _, manifest = study
    cache = Path(manifest["maps"]["attention"]["path"])
    provenance = json.loads((cache / "provenance.json").read_text())
    provenance["context_membership"]["image_000001"][-1] = "image_not_training"
    save(cache / "provenance.json", provenance)
    with pytest.raises(RuntimeError, match="three other training views"):
        validate_cache(manifest["pack"], cache)


def test_manifest_accepts_matched_four_view_maps(study):
    path, _ = study
    _, audits = validate_manifest(path)
    assert set(audits) == {"magnitude", "attention", "shuffled_attention"}


def test_shifted_control_must_preserve_exact_histogram(study):
    path, manifest = study
    cache = Path(manifest["maps"]["shuffled_attention"]["path"])
    target = cache / "image_000001.npz"
    target.unlink()
    values = np.full((518, 518), .5, dtype=np.float16)
    values[0, 0] = .25
    np.savez_compressed(target, saliency=values)
    provenance = json.loads((cache / "provenance.json").read_text())
    provenance["cache_sha256"][target.name] = sha(target)
    save(cache / "provenance.json", provenance)
    manifest["maps"]["shuffled_attention"]["provenance_sha256"] = sha(cache / "provenance.json")
    save(path, manifest)
    with pytest.raises(RuntimeError, match="histogram"):
        validate_manifest(path)


def test_derived_runner_preserves_resource_guard_and_uses_declared_seed():
    source = (SCRIPTS / "run_canonical_components.py").read_text()
    derived, edits = derive_source(source)
    compile(derived, "attention_derived.py", "exec")
    assert 'check_growth(before, selected)' in derived
    assert '"--seed", str(spec["training_seed"])' in derived
    assert 'knobs = spec["arms"][arm]' in derived
    assert 'feature_cache_dirs' in derived
    assert len(edits) == 11
    assert 'attention_error_priority(guide.saliency, priority_rgb' in derived
    assert 'model.info["saliency_map"] = priority.detach()' in derived


def test_first_stage_arms_isolate_maps_and_loss_placement():
    assert len(ARMS) == 10
    assert all(knobs["beta"] == 0 for knobs in ARMS.values())
    assert ARMS["magnitude_adc"]["density"] == ARMS["attention_adc"]["density"] == ARMS["shifted_attention_adc"]["density"] == .25
    assert ARMS["magnitude_adc"]["weighted"] is False
    assert ARMS["attention_adc_l1"]["saliency_l1_lambda"] == .25
    assert ARMS["error_adc"]["priority_mode"] == "error_only"
    assert ARMS["attention_error_adc"]["priority_mode"] == "attention_error"
    assert ARMS["shifted_attention_error_adc"]["map_kind"] == "shuffled_attention"


@pytest.mark.parametrize("mode", ["error_only", "attention_error"])
def test_dynamic_wrapper_uses_actual_gt_and_preserves_native_rgb_gradient(mode):
    from fsgr.research.attention_priority import attention_error_priority
    derived, _ = derive_source((SCRIPTS / "run_canonical_components.py").read_text())
    function = next(n for n in ast.walk(ast.parse(derived)) if isinstance(n, ast.FunctionDef) and n.name == "losses")
    pred = torch.linspace(.05, .7, 8 * 10 * 3).reshape(8, 10, 3).requires_grad_()
    raw_gt = torch.linspace(.9, .2, 16 * 20 * 3).reshape(16, 20, 3)
    mask = torch.ones(16, 20, 1)
    mask[:4] = 0
    background = torch.tensor([.1, .2, .3])
    attention = torch.linspace(0, 1, 12 * 12).reshape(12, 12).requires_grad_()
    model = SimpleNamespace(_last_guide=SimpleNamespace(saliency=attention), step=600, info={},
        get_gt_img=lambda image: image[::2, ::2],
        composite_with_background=lambda image, bg: image * .9 + bg * .1,
        _downscale_if_required=lambda value: value[::2, ::2])
    actual_gt = model.composite_with_background(model.get_gt_img(raw_gt), background)
    actual_mask = mask[::2, ::2]
    native_loss = ((pred - actual_gt) * actual_mask).square().mean()
    returned_loss = {"main_loss": native_loss}
    audit = dict(active_steps=0, zero_priority_steps=0, map_sizes=[], samples=[])
    namespace = dict(torch=torch, model=model, knobs=dict(beta=0, priority_mode=mode),
        stats=dict(priority_audit=audit), get_loss=lambda *args: returned_loss)
    exec(compile(ast.fix_missing_locations(ast.Module(body=[function], type_ignores=[])), "dynamic_wrapper", "exec"), namespace)
    outputs, batch = dict(rgb=pred, background=background), dict(image=raw_gt, mask=mask)
    actual_loss = namespace["losses"](outputs, batch)
    expected, _ = attention_error_priority(attention, pred * actual_mask, actual_gt * actual_mask, mode=mode)
    assert actual_loss is returned_loss
    torch.testing.assert_close(model.info["saliency_map"], expected, rtol=0, atol=0)
    assert model.info["saliency_map"].shape == (8, 10)
    assert not model.info["saliency_map"].requires_grad
    native_loss.backward()
    torch.testing.assert_close(pred.grad, 2 * (pred.detach() - actual_gt) * actual_mask.square() / pred.numel())
    assert attention.grad is None
    assert audit["active_steps"] == 1
    assert audit["samples"][0]["step"] == 600
