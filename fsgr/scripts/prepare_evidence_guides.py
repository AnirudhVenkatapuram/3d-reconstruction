"""Prepare a complete, training-only guide cache with immutable provenance."""
from pathlib import Path
import hashlib
import json
import sys


def prepare(run):
    from fsgr.precompute_features import main
    from fsgr.feature_cache import FeatureCache

    spec = json.loads((run / "spec.json").read_text())
    if spec.get("derive_guides_from"):
        from derive_evidence_guides import derive
        return derive(run)
    pack = Path(spec["pack"])
    cache = Path(spec["feature_cache_dir"])
    if (cache / "provenance.json").exists():
        raise RuntimeError("Refusing to change a previously finalized guide cache")
    transforms = json.loads((pack / "transforms.json").read_text())
    train = transforms["train_filenames"]
    expected = {Path(name).stem for name in train}
    if not expected or len(expected) != len(train):
        raise RuntimeError("Training split is empty or has ambiguous stems")
    main(["--pack", str(pack), "--out", str(cache), "--vggt-checkpoint", spec["vggt_checkpoint"],
          "--vggt-path", str(run / "source/python"), "--device", "cuda",
          "--saliency-kind", spec.get("guide_saliency_kind", "activation")])
    if set(FeatureCache(cache).stems()) != expected:
        raise RuntimeError("Guide cache membership differs from declared training pool")
    receipt = dict(pack=str(pack), train_only=True, single_image_context=True,
        transforms_sha256=hashlib.sha256((pack / "transforms.json").read_bytes()).hexdigest(),
        input_sha256={name:hashlib.sha256((pack / name).read_bytes()).hexdigest() for name in train},
        source_sha256=spec["source_sha256"], vggt_checkpoint=spec["vggt_checkpoint"],
        original_layer_indices_retained=list(range(24)), image_size=518, patch_size=14,
        saliency_kind=spec.get("guide_saliency_kind", "activation"),
        cache_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest()
                      for p in sorted(cache.iterdir()) if p.is_file()})
    (cache / "provenance.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print("GUIDES_COMPLETE", len(expected), flush=True)


if __name__ == "__main__":
    prepare(Path(sys.argv[1]))
