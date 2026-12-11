"""Training-only input-rotation and uniform-image guide diagnostics.

These probes characterize spatial dependence, not reconstruction accuracy or
ground-truth saliency. Rotation sensitivity alone does not establish a defect.
"""
from pathlib import Path
import hashlib
import json
import sys

import numpy as np
import torch


def correlation(a, b):
    x, y = a.float().flatten(), b.float().flatten()
    x, y = x-x.mean(), y-y.mean()
    denominator = x.norm()*y.norm()
    return float((x*y).sum()/denominator) if denominator > 1e-12 else None


def main(run):
    from fsgr.precompute_features import _load_image_chw
    from fsgr.vggt_backbone import load_frozen_vggt, vggt_aggregate
    from fsgr.feature_extraction import saliency_from_tokens
    from fsgr.research.guide_maps import derive_map, feature_contrast
    from PIL import Image, ImageDraw

    spec = json.loads((run / "spec.json").read_text())
    for name, digest in spec["source_sha256"].items():
        if hashlib.sha256((run / "source" / name).read_bytes()).hexdigest() != digest:
            raise RuntimeError("Diagnostic source changed: " + name)
    output = run / "probe"
    if output.exists():
        raise RuntimeError("Refusing to overwrite diagnostic outputs")
    output.mkdir()
    torch.set_num_threads(4)
    torch.manual_seed(42)
    model = load_frozen_vggt(spec["vggt_checkpoint"], device=torch.device("cuda"),
                             vggt_path=str(run / "source/python"))

    @torch.no_grad()
    def maps(image):
        layers, start = vggt_aggregate(model, image[None, None].cuda())
        features = layers[-1][0, 0, start:].reshape(37, 37, -1).float().cpu()
        norm = features.norm(dim=-1)
        saliency = saliency_from_tokens(features[None, None], 518, 518)[0, 0]
        contrast = derive_map("feature_contrast", features.half().float(), image.cpu(), (518, 518))
        raw_contrast = feature_contrast(features.half().float())
        return dict(saliency=saliency, contrast=contrast), dict(token_norm_mean=float(norm.mean()),
            token_norm_std=float(norm.std()), token_norm_min=float(norm.min()), token_norm_max=float(norm.max()),
            feature_contrast_mean=float(raw_contrast.mean()), feature_contrast_std=float(raw_contrast.std()))

    pack = Path(spec["pack"])
    transforms = json.loads((pack / "transforms.json").read_text())
    train = sorted(transforms["train_filenames"])
    selected = [train[i] for i in np.linspace(0, len(train)-1, 5).round().astype(int)]
    inputs = [(Path(name).stem, torch.from_numpy(_load_image_chw(pack / name, 518)),
               dict(source=str(pack/name), source_sha256=hashlib.sha256((pack/name).read_bytes()).hexdigest()))
              for name in selected]
    inputs += [("uniform_grey", torch.full((3, 518, 518), .5), dict(uniform_value=.5)),
               ("uniform_black", torch.zeros(3, 518, 518), dict(uniform_value=0.))]
    canvas = Image.new("RGB", (5*300, len(inputs)*250), "white")
    draw = ImageDraw.Draw(canvas)
    records = []
    height = torch.linspace(0, 1, 518)[:, None].expand(518, 518)
    for row, (name, image, identity) in enumerate(inputs):
        original, raw = maps(image)
        rotated, raw_rotated = maps(image.flip((1, 2)))
        reoriented = {key:value.flip((0, 1)) for key,value in rotated.items()}
        metrics = dict(name=name, identity=identity, original_raw_statistics=raw,
            rotated_raw_statistics=raw_rotated,
            magnitude_rotation_correlation=correlation(original["saliency"], reoriented["saliency"]),
            contrast_rotation_correlation=correlation(original["contrast"], reoriented["contrast"]),
            magnitude_height_correlation=correlation(original["saliency"], height),
            rotated_back_magnitude_height_correlation=correlation(reoriented["saliency"], height))
        records.append(metrics)
        print(json.dumps(metrics), flush=True)
        rgb = Image.fromarray((image.permute(1, 2, 0).numpy()*255).round().astype(np.uint8)).resize((300, 226))
        canvas.paste(rgb, (0, row*250+24)); draw.text((4, row*250+5), name, fill="black")
        panels = [("Magnitude", original["saliency"]), ("Magnitude rotated back", reoriented["saliency"]),
                  ("Feature contrast", original["contrast"]), ("Contrast rotated back", reoriented["contrast"])]
        for col, (label, values) in enumerate(panels, 1):
            a = values.numpy()
            heat = np.stack((a, np.zeros_like(a), 1-a), -1)
            heat = Image.fromarray((heat*255).round().astype(np.uint8)).resize((300, 226))
            canvas.paste(heat, (col*300, row*250+24)); draw.text((col*300+4, row*250+5), label, fill="black")
        np.savez_compressed(output/(name+".npz"), **{key:value.numpy() for key,value in original.items()},
            **{"rotated_back_"+key:value.numpy() for key,value in reoriented.items()})
    canvas.save(output / "guide_rotation_panels.png")
    result = dict(training_images_only=True, reporting_test_scored=False,
        purpose="Spatial-dependence diagnostic; not a saliency-ground-truth test or reconstruction metric.",
        rotation="180 degrees, maps rotated back before correlation; matched single-image context and fp32 guide forwards",
        records=records)
    (output / "RESULTS.json").write_text(json.dumps(result, indent=2)+"\n")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
