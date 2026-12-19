"""Frozen-scene, training-camera-only alignment diagnostic.

This is a calibration control, not an FSGR architecture or geometry improvement.
No held-out camera is fit; reconstruction train/reporting overlap is explicit.
"""
import argparse
import hashlib
import json
import random
import time
from pathlib import Path

import numpy as np
import torch


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base-study", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--steps", type=int, default=2000)
    args = p.parse_args()
    if args.output.exists():
        raise RuntimeError("Refusing existing pose-probe output")
    args.output.mkdir(parents=True)
    spec = json.loads((args.base_study / "spec.json").read_text())
    for name,key in (("config","base_config_sha256"),("checkpoint","checkpoint_sha256")):
        if sha(Path(spec[name])) != spec[key]:
            raise RuntimeError("Base source artifact changed")
    from nerfstudio.utils.eval_utils import eval_setup
    from nerfstudio.cameras.lie_groups import exp_map_SO3xR3
    from fsgr.research.controls import camera_indices, gaussian_hashes
    from PIL import Image
    from torchmetrics.functional.image import peak_signal_noise_ratio, structural_similarity_index_measure
    from torchmetrics.image.lpip import LearnedPerceptualImagePatchSimilarity
    torch.set_num_threads(4)
    torch.manual_seed(42)
    random.seed(42)
    np.random.seed(42)
    _, pipeline, checkpoint, step = eval_setup(Path(spec["config"]), test_mode="val")
    if step != 29999:
        raise RuntimeError("Unexpected base step")
    model = pipeline.model.eval().requires_grad_(False)
    if model.config.camera_optimizer.mode != "off" or model.config.use_bilateral_grid:
        raise RuntimeError("Probe requires a fixed-camera, native RGB base")
    dm = pipeline.datamanager
    _ = dm.cached_train
    _ = dm.cached_eval
    names = [Path(x) for x in dm.train_dataset.image_filenames]
    declared = json.loads((Path(spec["pack"]) / "transforms.json").read_text())
    val_names = {Path(x).stem for x in declared["val_filenames"]}
    val_indices = [i for i,name in enumerate(names) if name.stem in val_names]
    if not val_names or len(val_indices) != len(val_names):
        raise RuntimeError("This probe requires the explicit reconstruction validation views in training")
    reporting_names = {Path(x).stem for x in declared["test_filenames"]}
    poses = torch.nn.ParameterList([torch.nn.Parameter(torch.zeros(6, device=pipeline.device)) for _ in names])
    optimizers = [torch.optim.Adam([pose], lr=.001) for pose in poses]
    centers = dm.train_dataset.cameras.camera_to_worlds[:,:3,3]
    radius = (centers-centers.mean(dim=0)).norm(dim=-1).median().item()
    translation_bound = max(.005 * radius, 1e-5)
    rotation_bound = np.deg2rad(1.)
    before = gaussian_hashes(model)

    def camera(index, corrected):
        cam = dm.train_dataset.cameras[index:index+1].to(pipeline.device)
        if corrected:
            adjustment = exp_map_SO3xR3(poses[index][None])
            base = cam.camera_to_worlds
            cam.camera_to_worlds = torch.cat((adjustment[:,:,:3] @ base[:,:,:3],
                                            base[:,:,3:] + adjustment[:,:,3:]), dim=-1)
        return cam

    def gt_image(index):
        image = dm.cached_train[index]["image"].to(pipeline.device)
        return image.float()/255 if image.dtype == torch.uint8 else image.float()

    def evaluate(label, corrected):
        directory = args.output / label
        pairs = directory / "pairs"
        pairs.mkdir(parents=True)
        lpips = LearnedPerceptualImagePatchSimilarity(net_type="alex", normalize=True).to(pipeline.device)
        rows = []
        with torch.no_grad():
            for index in val_indices:
                rgb = model.get_outputs(camera(index, corrected))["rgb"].clamp(0,1)
                gt = gt_image(index)
                canonical = torch.from_numpy(np.asarray(Image.open(names[index]).convert("RGB")).copy()).to(gt)/255
                if rgb.shape != canonical.shape or not torch.allclose(gt, canonical, atol=1e-7, rtol=0):
                    raise RuntimeError("Pose probe differs from canonical RGB grid")
                a,b = rgb.permute(2,0,1)[None],gt.permute(2,0,1)[None]
                lpips.reset()
                row = dict(image_stem=names[index].stem, source_sha256=sha(names[index]),
                           psnr=float(peak_signal_noise_ratio(a,b,data_range=1.)),
                           ssim=float(structural_similarity_index_measure(a,b,data_range=1.)), lpips=float(lpips(a,b)))
                for prefix,value in (("gt",gt),("pred",rgb)):
                    path = pairs / f'{prefix}_{names[index].stem}.png'
                    Image.fromarray(np.round(value.cpu().numpy()*255).astype(np.uint8)).save(path)
                    row["ground_truth_sha256" if prefix == "gt" else "prediction_sha256"] = sha(path)
                rows.append(row)
        payload = dict(split="reconstruction_validation", num_images=len(rows), per_image=rows,
            aggregate={key:float(np.mean([r[key] for r in rows])) for key in ("psnr","ssim","lpips")},
            calibration_adjusted=corrected, gaussian_geometry_changed=False,
            train_validation_overlap=len(val_indices), train_reporting_overlap=len(reporting_names & {x.stem for x in names}))
        (directory / "metrics.json").write_text(json.dumps(payload,indent=2)+"\n")

    evaluate("base_validation", False)
    logs = []
    started = time.monotonic()
    for iteration,index in enumerate(camera_indices(len(names),42,args.steps)):
        optimizer = optimizers[index]
        optimizer.zero_grad(set_to_none=True)
        rgb = model.get_outputs(camera(index, True))["rgb"]
        gt = gt_image(index)
        photo = .8*(rgb-gt).abs().mean()+.2*(1-model.ssim(rgb.permute(2,0,1)[None],gt.permute(2,0,1)[None]))
        regularizer = .01*poses[index][:3].square().sum()+.001*poses[index][3:].square().sum()
        loss = photo+regularizer
        if not loss.requires_grad:
            raise RuntimeError("Renderer does not preserve camera-pose gradients")
        loss.backward()
        if poses[index].grad is None or not torch.isfinite(poses[index].grad).all():
            raise FloatingPointError("Missing or nonfinite pose gradient")
        optimizer.step()
        with torch.no_grad():
            for part,bound in ((poses[index][:3],translation_bound),(poses[index][3:],rotation_bound)):
                part.mul_((part.new_tensor(bound)/part.norm().clamp_min(1e-12)).clamp(max=1))
        if iteration%100 == 0 or iteration == args.steps-1:
            row=dict(step=iteration, image=names[index].stem, photo=float(photo), gradient_norm=float(poses[index].grad.norm()))
            print(json.dumps(row),flush=True)
            logs.append(row)
    torch.cuda.synchronize()
    after = gaussian_hashes(model)
    if before != after:
        raise RuntimeError("Frozen scene changed during camera-only probe")
    adjustments = torch.stack(list(poses)).detach().cpu()
    torch.save(dict(pose_adjustments=adjustments, image_filenames=[str(x) for x in names],
                    base_checkpoint=str(checkpoint), convention="world rotation pre-multiply and additive world translation"), args.output / "camera_adjustments.pt")
    receipt = dict(steps=args.steps, seconds=time.monotonic()-started, gpu=torch.cuda.get_device_name(),
        translation_bound=translation_bound, rotation_bound_degrees=1., learning_rate=.001,
        gaussian_hashes_before=before, gaussian_hashes_after=after, geometry_unchanged=before==after,
        translation_norm_median=float(adjustments[:,:3].norm(dim=-1).median()),
        rotation_degrees_median=float(torch.rad2deg(adjustments[:,3:].norm(dim=-1)).median()),
        train_validation_overlap=len(val_indices), train_reporting_overlap=len(reporting_names & {x.stem for x in names}),
        reporting_test_evaluator_loaded=False, reporting_test_scored=False,
        claim="Calibration-only diagnostic; no FSGR architecture or scene-geometry improvement", log=logs)
    (args.output / "training.json").write_text(json.dumps(receipt,indent=2)+"\n")
    evaluate("final_validation", True)
    evaluate("fixed_camera_validation", False)
    print("COMPLETE camera alignment probe",flush=True)


if __name__ == "__main__":
    main()
