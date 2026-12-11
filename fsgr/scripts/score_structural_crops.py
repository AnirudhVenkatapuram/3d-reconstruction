"""Exploratory metrics on fixed AI-defined validation crops, never report views.

This does not establish human importance or change the whole-image endpoint.
The same saved rectangles are used for every method and seed.
"""
import argparse
import hashlib
import importlib.metadata
import json
from pathlib import Path
import statistics


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def parameter_hashes(model):
    return {k: hashlib.sha256(v.detach().cpu().contiguous().numpy().tobytes()).hexdigest()
            for k, v in model.state_dict().items()}


def run(plan_path):
    import numpy as np
    import torch
    from PIL import Image
    from dreamsim import dreamsim
    from torchmetrics.functional.image import peak_signal_noise_ratio, structural_similarity_index_measure
    from torchmetrics.image.lpip import LearnedPerceptualImagePatchSimilarity
    plan = read(plan_path)
    output = Path(plan["output"])
    if (output / "ROI_RESULTS.json").exists():
        raise RuntimeError("Preserve existing region results")
    for name, digest in plan["input_sha256"].items():
        if sha(name) != digest:
            raise RuntimeError("Region plan input changed: " + name)
    if sha(__file__) != plan["script_sha256"]:
        raise RuntimeError("Region evaluator source changed")
    if importlib.metadata.version("dreamsim") != "0.2.1":
        raise RuntimeError("Expected pinned DreamSim0.2.1")
    if not torch.cuda.is_available() or torch.cuda.get_device_name() != "NVIDIA RTX A6000":
        raise RuntimeError("Expected allocated A6000")
    torch.set_num_threads(4)
    model, preprocess = dreamsim(pretrained=True, dreamsim_type="open_clip_vitb32",
                                  device="cuda", cache_dir="/scratch/qzf7nj/models/dreamsim")
    model.eval().requires_grad_(False)
    hashes = parameter_hashes(model)
    if hashes != plan["dreamsim_parameter_sha256"]:
        raise RuntimeError("Crop and original whole-image DreamSim weights differ")
    lpips = LearnedPerceptualImagePatchSimilarity(net_type="alex", normalize=True).cuda().eval()
    regions = read(plan["regions"])["regions"]
    boxes = {r["stem"]: r for r in regions}
    rows = []
    for task in plan["tasks"]:
        directory = Path(task["case"]) / task["arm"]
        metric_path, audit_path = directory / "validation/metrics_dreamsim.json", directory / "component_audit.json"
        row = dict(task=task, status="missing_or_failed", failures={p.name: read(p) for p in directory.glob("*FAILURE.json")})
        if not metric_path.exists() or not audit_path.exists():
            rows.append(row)
            continue
        metric, audit = read(metric_path), read(audit_path)
        spec = read(Path(task["case"]) / "spec.json")
        data = read(Path(spec["pack"]) / "transforms.json")
        if (spec["protocol"] != "heldout" or spec["evaluation_images_intentionally_in_training"]
                or set(data["train_filenames"]) & set(data["val_filenames"] + data["test_filenames"])):
            raise RuntimeError("Region evaluator requires genuinely held-out student/teacher RGB")
        if (audit["iterations"] != 30000 or audit["status"] != "passed" or metric["num_images"] != 5
                or metric["reporting_test_scored"] or {v["image_stem"] for v in metric["per_image"]} != set(boxes)):
            raise RuntimeError("Unexpected checkpoint or validation views")
        scored = []
        for v in metric["per_image"]:
            stem = v["image_stem"]
            if v["ground_truth_sha256"] != plan["ground_truth_sha256"][stem]:
                raise RuntimeError("Methods do not share the declared reference pixels")
            ref = directory / "validation/pairs" / ("gt_" + stem + ".png")
            pred = directory / "validation/pairs" / ("pred_" + stem + ".png")
            if sha(ref) != v["ground_truth_sha256"] or sha(pred) != v["prediction_sha256"]:
                raise RuntimeError("Scored source image changed")
            box = tuple(boxes[stem]["box_xyxy_pixels"])
            with Image.open(ref) as a, Image.open(pred) as b:
                if a.size != b.size or not (0 <= box[0] < box[2] <= a.width and 0 <= box[1] < box[3] <= a.height):
                    raise RuntimeError("Invalid shared crop coordinates")
                gt, rgb = a.convert("RGB").crop(box), b.convert("RGB").crop(box)
            if min(gt.size) < 64:
                raise RuntimeError("Reject tiny upsampled detail crops")
            ta = torch.from_numpy(np.asarray(gt).copy()).cuda().float().permute(2, 0, 1)[None] / 255
            tb = torch.from_numpy(np.asarray(rgb).copy()).cuda().float().permute(2, 0, 1)[None] / 255
            with torch.no_grad():
                distance = float(model(preprocess(gt).cuda(), preprocess(rgb).cuda()).item())
                lpips.reset()
                lp = float(lpips(ta, tb))
                psnr = float(peak_signal_noise_ratio(ta, tb, data_range=1.))
                ssim = float(structural_similarity_index_measure(ta, tb, data_range=1.))
                dx = ((ta[:, :, :, 1:] - ta[:, :, :, :-1]) - (tb[:, :, :, 1:] - tb[:, :, :, :-1])).abs().mean()
                dy = ((ta[:, :, 1:, :] - ta[:, :, :-1, :]) - (tb[:, :, 1:, :] - tb[:, :, :-1, :])).abs().mean()
                gradient = float((dx + dy) / 2)
            scored.append(dict(stem=stem, crop_xyxy=list(box), crop_wh=list(gt.size), dreamsim=distance,
                psnr=psnr, ssim=ssim, lpips=lp, gradient_mae=gradient,
                gt_sha256=v["ground_truth_sha256"], pred_sha256=v["prediction_sha256"],
                crop_gt_pixel_sha256=hashlib.sha256(gt.tobytes()).hexdigest(),
                crop_pred_pixel_sha256=hashlib.sha256(rgb.tobytes()).hexdigest()))
        row.update(status="complete" if not row["failures"] else "complete_with_failure", per_region=scored,
                   aggregate={k: statistics.mean(v[k] for v in scored) for k in ["dreamsim", "psnr", "ssim", "lpips", "gradient_mae"]},
                   whole_image_aggregate=metric["aggregate"], source_metric_sha256=sha(metric_path))
        rows.append(row)
        print(json.dumps(dict(seed=task["seed"], arm=task["arm"], crop_dreamsim=row["aggregate"]["dreamsim"])), flush=True)
    result = dict(rows=rows, region_definition_sha256=sha(plan["regions"]), plan_sha256=sha(plan_path),
        completed=sum(r["status"] == "complete" for r in rows), expected=len(rows),
        reporting_test_scored=False, human_verified=False, confirmatory_importance_claim=False,
        whole_image_primary_endpoint_changed=False, automatic_method_promotion=False,
        scope="Exploratory image fidelity in five fixed AI-defined structural crops, not human importance or 3D accuracy",
        metric_provenance=dict(dreamsim_version="0.2.1", dreamsim_type="open_clip_vitb32",
            dreamsim_parameter_sha256=hashes, lpips_parameter_sha256=parameter_hashes(lpips),
            torch_version=torch.__version__, torchmetrics_version=importlib.metadata.version("torchmetrics"),
            preprocessing=repr(preprocess), gradient_definition="Mean absolute mismatch of horizontal/vertical RGB finite differences, averaged; pixel range[0,1]"))
    (output / "ROI_RESULTS.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--plan", type=Path, required=True)
    args = p.parse_args()
    run(args.plan)
