"""Matched pilot for bounded sparse appearance adaptation; no test-driven selection."""
from __future__ import annotations

import argparse
import copy
import gc
import hashlib
import json
import random
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from fsgr.research.appearance import AppearanceBank, combine_image_gradients, select_indices
from fsgr.research.rendering import FrozenRenderer


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2) + "\n")


def setup(spec):
    from nerfstudio.utils.eval_utils import eval_setup
    torch.set_num_threads(4)
    torch.manual_seed(spec["seed"])
    random.seed(spec["seed"])
    np.random.seed(spec["seed"])
    _, pipeline, checkpoint, step = eval_setup(Path(spec["config"]), test_mode="test")
    if step != 29999:
        raise RuntimeError("Unexpected base checkpoint")
    model = pipeline.model
    model.eval()
    renderer = FrozenRenderer(model).cuda()
    # Materializing the cache also applies any camera undistortion updates.
    _ = pipeline.datamanager.cached_train
    _ = pipeline.datamanager.cached_eval
    return pipeline, model, renderer, str(checkpoint)


class Guide:
    def __init__(self, spec):
        from fsgr.vggt_backbone import load_frozen_vggt
        self.model = load_frozen_vggt(spec["vggt_checkpoint"], device=torch.device("cuda"))
        self.cache = Path(spec["cache"])
        self.targets = {}
        self.matched = spec.get("feature_targets", "cached") == "matched"

    def tokens(self, rgb):
        from fsgr.vggt_backbone import vggt_aggregate
        from fsgr.feature_extraction import select_perceptual_tokens
        x = F.interpolate(rgb.permute(2, 0, 1)[None], size=(518, 518), mode="bilinear", align_corners=False)
        layers, start = vggt_aggregate(self.model.eval(), x[None], checkpoint_forward=True)
        return select_perceptual_tokens(layers, start)

    def target(self, stem, gt=None):
        if stem not in self.targets:
            if self.matched:
                if gt is None:
                    raise ValueError("Matched targets require the actual GT tensor")
                with torch.no_grad():
                    self.targets[stem] = self.tokens(gt).detach().cpu()
            else:
                with np.load(self.cache / (stem + ".npz")) as data:
                    self.targets[stem] = torch.from_numpy(data["tokens"].astype(np.float32))
        return self.targets[stem].cuda()

    def loss(self, rgb, stem, gt=None):
        from fsgr.losses import perceptual_vggt
        return perceptual_vggt(self.tokens(rgb), self.target(stem, gt))


def train_view(pipeline, index):
    dm = pipeline.datamanager
    camera = dm.train_dataset.cameras[index:index+1].to("cuda")
    gt = dm.cached_train[index]["image"].cuda()
    if gt.dtype == torch.uint8:
        gt = gt.float()/255
    stem = Path(dm.train_dataset.image_filenames[index]).stem
    return camera, gt[..., :3], stem


def photo_loss(model, rgb, gt):
    return .8*(rgb-gt).abs().mean() + .2*(1-model.ssim(rgb.permute(2, 0, 1)[None], gt.permute(2, 0, 1)[None]))


def measure(model, rgb, gt):
    metrics, _ = model.get_image_metrics_and_images({"rgb": rgb, "background": model.background_color}, {"image": gt})
    return metrics


def evaluate(pipeline, model, renderer, bank, out, spec, split, reference_renderer=None):
    from torchvision.utils import save_image
    dm = pipeline.datamanager
    pairs = out / (split + "_pairs")
    pairs.mkdir(parents=True, exist_ok=True)
    rows = []
    if split == "val":
        names = {Path(x).stem for x in json.loads((Path(spec["pack"])/"transforms.json").read_text())["val_filenames"]}
        iterable = [train_view(pipeline, i) for i,p in enumerate(dm.train_dataset.image_filenames) if Path(p).stem in names]
    else:
        iterable = [(cam, batch["image"].cuda().float()/255 if batch["image"].dtype == torch.uint8 else batch["image"].cuda(),
                     Path(dm.eval_dataset.image_filenames[int(batch["image_idx"])]).stem)
                    for cam,batch in dm.fixed_indices_eval_dataloader]
    latency = []
    with torch.no_grad():
        for camera, gt, stem in iterable:
            camera = camera.to("cuda")
            rgb = renderer(camera, bank)
            base = reference_renderer(camera) if reference_renderer is not None else renderer(camera)
            if bank is not None and getattr(bank,"enforce_bound",True) and float((rgb-base).abs().max()) > bank.epsilon+5e-5:
                raise RuntimeError("Composited RGB bound violated")
            torch.cuda.synchronize(); start=time.perf_counter()
            for _ in range(3):
                _ = renderer(camera, bank)
            torch.cuda.synchronize();latency.append((time.perf_counter()-start)/3)
            row={"image_stem":stem, **measure(model,rgb,gt), "max_rgb_change":float((rgb-base).abs().max())}
            rows.append(row)
            save_image(gt.permute(2,0,1).cpu(),pairs/("gt_"+stem+".png"))
            save_image(rgb.permute(2,0,1).cpu(),pairs/("pred_"+stem+".png"))
    payload={"step":spec.get("evaluation_step",29999),"num_images":len(rows),"split":split,"per_image":rows,
        "aggregate":{key:float(np.mean([x[key] for x in rows])) for key in ["psnr","ssim","lpips"]},
        "median_render_seconds":float(np.median(latency)),"base_checkpoint":spec["checkpoint"],
        "adapter_steps":spec.get("adapter_steps",0 if bank is None else spec["steps"]),
        "continuation_steps":spec.get("continuation_steps",0),"experiment":spec}
    metric=out/(split+".json");save(metric,payload)
    script=Path(spec["run_dir"])/"source/scripts/run_dreamsim_metrics.py"
    subprocess.run([spec["dreamsim_python"],str(script),"--pair-dir",str(pairs),"--metrics-json",str(metric),
        "--dreamsim-type","open_clip_vitb32","--output-json",str(metric)],check=True)
    return json.loads(metric.read_text())


def audit(spec, out):
    pipeline, model, renderer, checkpoint=setup(spec)
    guide=Guide(spec)
    logs=[]
    for index in spec["allocation_views"]:
        camera,gt,stem=train_view(pipeline,index)
        with torch.no_grad():
            native=model.get_outputs_for_camera(camera)["rgb"]
            ours=renderer(camera)
        parity=float((native-ours).abs().max())
        if parity>5e-5:
            raise RuntimeError(f"Renderer is not a matched base: {parity}")
        # Actual image-side objective conflict, independent of optimizer scheduling.
        rgb=ours.detach().requires_grad_(True)
        photo=photo_loss(model,rgb,gt)
        feature=.1*guide.loss(rgb,stem,gt)
        gp=torch.autograd.grad(photo,rgb,retain_graph=True)[0]
        gf=torch.autograd.grad(feature,rgb)[0]
        _,stats=combine_image_gradients(gp,gf)
        with torch.no_grad():
            cache_floor=float(guide.loss(gt,stem,gt))
            from fsgr.losses import perceptual_vggt
            from fsgr.precompute_features import _load_image_chw
            raw_path=next((Path(spec['pack'])/'images').glob(stem+'.*'))
            raw=torch.from_numpy(_load_image_chw(raw_path,518)).permute(1,2,0).cuda()
            with np.load(Path(spec['cache'])/(stem+'.npz')) as data:
                old_target=torch.from_numpy(data['tokens'].astype(np.float32)).cuda()
            raw_floor=float(perceptual_vggt(guide.tokens(raw),old_target))
            old_training_floor=float(perceptual_vggt(guide.tokens(gt),old_target))
        logs.append({"stem":stem,"renderer_parity_max":parity,"photo_loss":float(photo),
            "original_weighted_feature_loss":float(feature),"gt_feature_floor":cache_floor,
            "raw_image_to_cached_feature_floor":raw_floor,"training_gt_to_cached_feature_floor":old_training_floor,**stats})
        del rgb,photo,feature,gp,gf
        gc.collect();torch.cuda.empty_cache()
    # Accumulate predicted descent opportunity from training views only.
    score=torch.zeros(len(renderer.means),device="cuda")
    observations=torch.zeros_like(score)
    for index in spec["allocation_views"]:
        camera,gt,stem=train_view(pipeline,index)
        delta=torch.zeros(len(renderer.means),3,device="cuda",requires_grad=True)
        rgb=renderer(camera,dense_delta=delta)
        p=photo_loss(model,rgb,gt)
        f=guide.loss(rgb,stem,gt)
        gp=torch.autograd.grad(p,rgb,retain_graph=True)[0]
        gf=torch.autograd.grad(f,rgb)[0]
        combined,_=combine_image_gradients(gp,gf,spec["gradient_ratio"])
        g=torch.autograd.grad(rgb,delta,grad_outputs=combined)[0]
        score += g.norm(dim=-1)
        observations += (g.abs().sum(-1)>0).float()
        del rgb,delta,gp,gf,g,combined,p,f
        gc.collect();torch.cuda.empty_cache()
    score=score/observations.clamp_min(1)
    torch.save({"scores":score.cpu(),"observations":observations.cpu(),"allocation_views":spec["allocation_views"]},out/"allocation.pt")
    frozen={k:hashlib.sha256(v.detach().cpu().numpy().tobytes()).hexdigest() for k,v in renderer.named_buffers() if k!="sh"}
    save(out/"audit.json",{"views":logs,"checkpoint":checkpoint,"gaussians":len(renderer.means),
        "geometry_hashes":frozen,"cuda_peak_bytes":torch.cuda.max_memory_allocated(),
        "claim":"Diagnostic and allocation scores only; no positive method result yet"})
    # Baseline is evaluated using exactly this renderer and scorer, before adapters.
    del guide;gc.collect();torch.cuda.empty_cache()
    model.requires_grad_(False)
    for split in ["val","test"]:
        evaluate(pipeline,model,renderer,None,out,spec,split)


def spatial_audit(spec, out):
    """Calibrate spatial capacity using only photometric training gradients."""
    pipeline,model,renderer,checkpoint=setup(spec)
    model.requires_grad_(False)
    signed=torch.zeros_like(renderer.means)
    score=torch.zeros(len(signed),device=signed.device)
    logs=[]
    for index in spec["allocation_views"]:
        camera,gt,stem=train_view(pipeline,index)
        with torch.no_grad():
            native=model.get_outputs_for_camera(camera)["rgb"]
            ours=renderer(camera)
        parity=float((native-ours).abs().max())
        if parity>5e-5:raise RuntimeError("Spatial audit renderer parity failed")
        delta=torch.zeros_like(renderer.means,requires_grad=True)
        rgb=renderer(camera,dense_delta=delta)
        loss=photo_loss(model,rgb,gt)
        gradient=torch.autograd.grad(loss,delta)[0]
        signed+=gradient.detach()
        score+=gradient.detach().norm(dim=-1)
        logs.append({"stem":stem,"renderer_parity_max":parity,"photo_loss":float(loss)})
        del rgb,delta,gradient,loss
    signed/=len(logs);score/=len(logs)
    torch.save({"scores":score.cpu(),"photo_color_gradients":signed.cpu(),
                "allocation_views":spec["allocation_views"]},out/"allocation.pt")
    save(out/"audit.json",{"views":logs,"checkpoint":checkpoint,"gaussians":len(signed),
        "geometry_hashes":{k:hashlib.sha256(v.detach().cpu().numpy().tobytes()).hexdigest()
                           for k,v in renderer.named_buffers() if k!="sh"},
        "cuda_peak_bytes":torch.cuda.max_memory_allocated(),"guide":"none",
        "claim":"Photo-only spatial allocation; no positive method claim yet"})
    for split in ["val","test"]:
        evaluate(pipeline,model,renderer,None,out,spec,split)


def pilot(spec,out,variant):
    pipeline,model,renderer,checkpoint=setup(spec)
    model.requires_grad_(False)
    settings=spec["variants"][variant]
    allocation=torch.load(Path(spec["run_dir"])/"audit/allocation.pt",weights_only=True)
    scores=allocation["scores"].cuda()
    if settings.get("bank")=="spatial":
        from fsgr.research.spatial import SpatialAppearanceBank
        bank=SpatialAppearanceBank(renderer.means,resolution=settings["resolution"],
            refinements=settings["refinements"],mode=settings["selection"],
            photo_gradients=allocation["photo_color_gradients"].cuda(),seed=spec["seed"],
            epsilon=spec["epsilon"])
        count=len(scores)
    else:
        count=round(len(scores)*settings["fraction"])
        indices=select_indices(scores,count,settings["selection"],spec["seed"])
        bank=AppearanceBank(indices,spec["epsilon"],degree=settings.get("degree",1),
                            enforce_bound=settings.get("enforce_bound",True)).cuda()
    optimizer=torch.optim.Adam(bank.parameters(),lr=spec["learning_rate"])
    guide=Guide(spec) if settings["feature"] else None
    rng=random.Random(spec["seed"]); order=[]
    log=[];torch.cuda.reset_peak_memory_stats();start=time.perf_counter()
    for step in range(spec["steps"]):
        if not order:
            order=list(range(len(pipeline.datamanager.train_dataset)));rng.shuffle(order)
        camera,gt,stem=train_view(pipeline,order.pop())
        optimizer.zero_grad(set_to_none=True)
        rgb=renderer(camera,bank)
        p=photo_loss(model,rgb,gt)
        record={"step":step,"stem":stem,"photo":float(p)}
        if guide is not None and step%spec["feature_every"]==0:
            f=guide.loss(rgb,stem,gt)
            gp=torch.autograd.grad(p,rgb,retain_graph=True)[0]
            gf=torch.autograd.grad(f,rgb)[0]
            gradient,stats=combine_image_gradients(gp,gf,spec["gradient_ratio"])
            rgb.backward(gradient)
            record.update({"feature":float(f),**stats})
            del f,gp,gf,gradient
        else:
            p.backward()
        optimizer.step()
        if not torch.isfinite(bank.coefficients).all():
            raise RuntimeError("Nonfinite adapter coefficients")
        if step%20==0 or step==spec["steps"]-1:
            record["elapsed_seconds"]=time.perf_counter()-start
            log.append(record);print(json.dumps(record),flush=True)
        del rgb,p
    torch.cuda.synchronize();seconds=time.perf_counter()-start
    state=bank.export() if hasattr(bank,"export") else {
        "indices":bank.indices.cpu(),"coefficients":bank.coefficients.detach().cpu(),"epsilon":bank.epsilon}
    state["base_checkpoint"]=checkpoint
    torch.save(state,out/"adapter.pt")
    save(out/"training.json",{"seconds":seconds,"peak_cuda_bytes":torch.cuda.max_memory_allocated(),
        "trainable_parameters":bank.coefficients.numel(),"selected_gaussians":count,"total_gaussians":len(scores),
        "adapter_file_bytes":(out/"adapter.pt").stat().st_size,"log":log,"spec":spec,"variant":variant,
        "deployment_model_note":"The frozen base is retained; adapter bytes are additional, not compression savings"})
    del guide;gc.collect();torch.cuda.empty_cache()
    for split in ["val","test"]:
        evaluate(pipeline,model,renderer,bank,out,spec,split)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir",type=Path,required=True)
    parser.add_argument("--stage",choices=["audit","pilot"],required=True)
    parser.add_argument("--variant",default="")
    args=parser.parse_args();spec=json.loads((args.run_dir/"spec.json").read_text())
    for name,digest in spec["source_sha256"].items():
        if hashlib.sha256((args.run_dir/"source"/name).read_bytes()).hexdigest()!=digest:
            raise RuntimeError(f"Source changed: {name}")
    out=args.run_dir/("audit" if args.stage=="audit" else args.variant)
    out.mkdir(parents=True,exist_ok=True)
    if args.stage=="audit":
        if spec.get("allocation_objective")=="spatial_photo":spatial_audit(spec,out)
        else:audit(spec,out)
    else:
        if spec['variants'][args.variant].get('bank')=='footprint':
            from fsgr.research.footprint import run_footprint
            run_footprint(spec,out,args.variant)
            return
        if spec['variants'][args.variant].get('bank') in ['native_stock','native_sh','attribute_swap']:
            from fsgr.research.controls import run_control
            run_control(spec,out,args.variant)
        else:pilot(spec,out,args.variant)


if __name__=="__main__":
    main()
