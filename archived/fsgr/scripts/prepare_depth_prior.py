"""Precompute confidence-masked VGGT depth from training images only."""
from pathlib import Path
import hashlib
import json
import sys

import numpy as np
import torch
import torch.nn.functional as F


def main(run):
    from fsgr.vggt_backbone import load_frozen_vggt
    from fsgr.research.depth_geometry import anchor_indices, anchor_similarity
    from vggt.utils.load_fn import load_and_preprocess_images_square
    from vggt.utils.pose_enc import pose_encoding_to_extri_intri

    spec = json.loads((run / "spec.json").read_text())
    for name, digest in spec["source_sha256"].items():
        if hashlib.sha256((run / "source" / name).read_bytes()).hexdigest() != digest:
            raise RuntimeError("Depth-prior source changed: " + name)
    cache = Path(spec["geometry_cache_dir"])
    if cache.exists():
        raise RuntimeError("Refusing to mix depth-cache attempts")
    cache.mkdir(parents=True)
    torch.set_num_threads(4)
    torch.manual_seed(42)
    pack = Path(spec["pack"])
    transforms = json.loads((pack / "transforms.json").read_text())
    frames = {f["file_path"]:dict(transforms, **f) for f in transforms["frames"]}
    names = sorted(transforms["train_filenames"])
    centers = np.array([frames[name]["transform_matrix"] for name in names], np.float64)[:, :3, 3]
    anchors = anchor_indices(centers)
    remaining = [i for i in range(len(names)) if i not in anchors]
    radius = float(np.median(np.linalg.norm(centers-centers.mean(0), axis=-1)))
    model = load_frozen_vggt(spec["vggt_checkpoint"], device=torch.device("cuda"),
                             vggt_path=str(run / "source/python"))
    entries, groups, first_anchor = {}, [], {}
    for group_number, begin in enumerate(range(0, len(remaining), 5)):
        selected = anchors+remaining[begin:begin+5]
        paths = [pack/names[i] for i in selected]
        images, coords = load_and_preprocess_images_square([str(p) for p in paths], target_size=518)
        x = images[None].cuda()
        with torch.no_grad():
            with torch.autocast("cuda", dtype=torch.bfloat16):
                layers, start = model.aggregator(x)
            layers = [layer.float() if layer is not None else None for layer in layers]
            pose = model.camera_head(layers)[-1]
            depth, confidence = model.depth_head(layers, images=x.float(), patch_start_idx=start)
            extrinsics, _ = pose_encoding_to_extri_intri(pose, (518, 518), build_intrinsics=False)
            ex = extrinsics[0].float().cpu().numpy()
            predicted = -(ex[:3, :3, :3].transpose(0, 2, 1) @ ex[:3, :3, 3:4])[..., 0]
            scale, _, _, calibration = anchor_similarity(predicted, centers[anchors])
            grids = []
            for coordinates in coords:
                x1,y1,x2,y2,_,_ = coordinates.tolist()
                # Pixel-center map from the canonical image to its padded square.
                xs = 2*(x1+(torch.arange(256,device='cuda')+.5)*(x2-x1)/256)/518-1
                ys = 2*(y1+(torch.arange(192,device='cuda')+.5)*(y2-y1)/192)/518-1
                yy,xx = torch.meshgrid(ys,xs,indexing='ij')
                grids.append(torch.stack((xx,yy),-1))
            grid = torch.stack(grids)
            targets = F.grid_sample(depth[0,...,0][:,None].float()*scale,grid,
                                    mode='bilinear',align_corners=False)[:,0].cpu().numpy()
            confidences = F.grid_sample(confidence[0][:,None].float(),grid,
                                        mode='bilinear',align_corners=False)[:,0].cpu().numpy()
        row = dict(group=group_number,images=[names[i] for i in selected],anchor_scale=scale,
                   calibration=calibration,anchor_repeat_shape_median_log_error={})
        for position,index in enumerate(selected):
            target,conf = targets[position],confidences[position]
            valid = np.isfinite(target)&np.isfinite(conf)&(target>.0105)&(target<10*radius)
            if valid.sum() < 100:
                raise RuntimeError('Too few valid geometric-prior pixels: '+names[index])
            threshold = np.quantile(conf[valid],.3)
            mask = valid&(conf>=threshold)
            if spec.get('confidence_policy','quantile')=='floor_filtered':
                # expp1 confidence has an exact lower bound of 1. Quantile
                # ties at that floor otherwise keep every unreliable pixel.
                mask &= conf>1.
            usable=bool(mask.sum()>=100)
            if not usable:mask[:]=False
            stem = Path(names[index]).stem
            if position < 3:
                if stem in first_anchor:
                    previous,previous_mask = first_anchor[stem]
                    joint = mask&previous_mask
                    ratios = np.log(target[joint]/previous[joint])
                    row['anchor_repeat_shape_median_log_error'][stem] = float(np.median(np.abs(ratios-np.median(ratios)))) if len(ratios) else None
                    continue
                first_anchor[stem] = target.copy(),mask.copy()
            path = cache/(stem+'.npz')
            np.savez_compressed(path,depth=np.where(valid,target,0).astype(np.float32),mask=mask,
                                confidence=np.where(valid,conf,1).astype(np.float32))
            entries[stem] = dict(npz=path.name,sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                image=names[index],source_sha256=hashlib.sha256((pack/names[index]).read_bytes()).hexdigest(),
                valid_fraction=float(mask.mean()),confidence_threshold=float(threshold),group=group_number,usable=usable)
        groups.append(row)
        print('DEPTH_GROUP',group_number,'targets',len(entries),flush=True)
        del layers,depth,confidence,pose,x
    if set(entries) != {Path(name).stem for name in names}:
        raise RuntimeError('Depth cache does not exactly match training cameras')
    if not any(entry['usable'] for entry in entries.values()):
        raise RuntimeError('No training frames have usable geometric-prior targets')
    index = dict(version=1,training_only=True,single_image_context=False,
        context='Three fixed training-camera anchors plus at most five training queries per group',
        pack=str(pack),transforms_sha256=hashlib.sha256((pack/'transforms.json').read_bytes()).hexdigest(),
        target_resolution=[192,256],entries=entries,groups=groups,
        source_sha256=spec['source_sha256'],vggt_checkpoint=spec['vggt_checkpoint'],
        reporting_test_scored=False,note='A geometric-prior control, not ground-truth depth or a full VGGS/DNGaussian reproduction')
    index['confidence_policy']=spec.get('confidence_policy','quantile')
    (cache/'index.json').write_text(json.dumps(index,indent=2)+'\n')
    print('DEPTH_CACHE_COMPLETE',len(entries),flush=True)


if __name__ == '__main__':
    main(Path(sys.argv[1]))
