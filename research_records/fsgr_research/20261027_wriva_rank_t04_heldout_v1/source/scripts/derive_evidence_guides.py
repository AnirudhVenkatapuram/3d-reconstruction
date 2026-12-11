"""Derive new spatial guide hypotheses from finalized training-only features."""
from pathlib import Path
import hashlib
import json


def derive(run):
    import torch
    from fsgr.feature_cache import FeatureCache
    from fsgr.precompute_features import _load_image_chw
    from fsgr.research.guide_maps import derive_map

    torch.set_num_threads(4)
    spec = json.loads((run / "spec.json").read_text())
    parent = Path(spec["derive_guides_from"])
    receipt = json.loads((parent / "provenance.json").read_text())
    pack = Path(spec["pack"])
    transforms = json.loads((pack / "transforms.json").read_text())
    if receipt["transforms_sha256"] != hashlib.sha256((pack / "transforms.json").read_bytes()).hexdigest():
        raise RuntimeError("Parent cache uses a different protocol pack")
    for name, digest in receipt["cache_sha256"].items():
        if hashlib.sha256((parent / name).read_bytes()).hexdigest() != digest:
            raise RuntimeError("Parent guide changed: " + name)
    images = {Path(x).stem:pack / x for x in transforms["train_filenames"]}
    source = FeatureCache(parent)
    if set(source.stems()) != set(images):
        raise RuntimeError("Parent cache must contain exactly the training images")
    targets = {arm:FeatureCache(directory) for arm, directory in spec["feature_cache_dirs"].items()}
    for cache in targets.values():
        if cache.index_path.exists():
            raise RuntimeError("Refusing to overwrite a derived cache: " + str(cache.root))
    rows = []
    for entry in source.entries():
        guide = source.load(entry.stem)
        rgb = torch.from_numpy(_load_image_chw(images[entry.stem], entry.image_h))
        row = dict(stem=entry.stem, original_saliency_top=float(guide.saliency[:entry.image_h//4].mean()),
                   original_saliency_bottom=float(guide.saliency[-entry.image_h//4:].mean()))
        original = guide.saliency
        for kind, cache in targets.items():
            guide.saliency = derive_map(kind, guide.semantic, rgb, (entry.image_h, entry.image_w))
            cache.save(entry.stem, guide, image_h=entry.image_h, image_w=entry.image_w, patch_size=entry.patch_size)
            row[kind] = dict(mean=float(guide.saliency.mean()),
                std=float(guide.saliency.std()), min=float(guide.saliency.min()), max=float(guide.saliency.max()),
                top=float(guide.saliency[:entry.image_h//4].mean()), bottom=float(guide.saliency[-entry.image_h//4:].mean()))
        guide.saliency = original
        rows.append(row)
    for kind, cache in targets.items():
        data = dict(receipt, derivation=kind, parent_provenance_sha256=hashlib.sha256((parent / "provenance.json").read_bytes()).hexdigest(),
            derivation_source_sha256=spec["source_sha256"], saliency_l1_lambda=1.,
            source_sha256=spec["source_sha256"], rank_distribution="Tie-aware midrank after bilinear upsampling; mean .5; lambda1, unit-mean L1 weights",
            cache_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(cache.root.iterdir()) if p.is_file()})
        (cache.root / "provenance.json").write_text(json.dumps(data, indent=2) + "\n")
    (run / "GUIDE_DERIVATION.json").write_text(json.dumps(dict(num_train=len(images), per_image=rows),indent=2) + "\n")
    print("DERIVED_GUIDES_COMPLETE", len(images), list(targets), flush=True)
