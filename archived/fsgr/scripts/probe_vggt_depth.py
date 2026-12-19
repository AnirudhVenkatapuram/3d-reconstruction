"""Eight-training-image VGGT depth/camera canary in the fixed WRIVA frame.

This is a diagnostic geometric-prior control, not a VGGS/DNGaussian
reproduction, optimized reconstruction, or ground-truth geometry evaluation.
"""
from pathlib import Path
import hashlib
import json
import sys

import numpy as np
import torch


def main(run):
    from fsgr.vggt_backbone import load_frozen_vggt
    from fsgr.research.depth_geometry import anchor_indices, anchor_similarity, original_pixels, backproject_wriva
    from vggt.utils.load_fn import load_and_preprocess_images_square
    from vggt.utils.pose_enc import pose_encoding_to_extri_intri
    from PIL import Image, ImageDraw
    from matplotlib import colormaps

    spec = json.loads((run / "spec.json").read_text())
    for name, digest in spec["source_sha256"].items():
        if hashlib.sha256((run / "source" / name).read_bytes()).hexdigest() != digest:
            raise RuntimeError("Depth-canary source changed: " + name)
    output = run / "probe"
    if output.exists():
        raise RuntimeError("Refusing to overwrite geometry canary")
    output.mkdir()
    torch.set_num_threads(4)
    torch.manual_seed(42)
    pack = Path(spec["pack"])
    transforms = json.loads((pack / "transforms.json").read_text())
    frames = {f["file_path"]:dict(transforms, **f) for f in transforms["frames"]}
    names = sorted(transforms["train_filenames"])
    poses = np.array([frames[name]["transform_matrix"] for name in names], dtype=np.float64)
    centers = poses[:, :3, 3]
    anchors = anchor_indices(centers)
    remaining = [i for i in range(len(names)) if i not in anchors]
    queries = [remaining[i] for i in np.linspace(0, len(remaining)-1, 5).round().astype(int)]
    selected = anchors+queries
    images, coords = load_and_preprocess_images_square([str(pack/names[i]) for i in selected], target_size=518)
    model = load_frozen_vggt(spec["vggt_checkpoint"], device=torch.device("cuda"),
                             vggt_path=str(run / "source/python"))
    x = images[None].cuda()
    torch.cuda.reset_peak_memory_stats()
    with torch.no_grad():
        with torch.autocast("cuda", dtype=torch.bfloat16):
            layers, start = model.aggregator(x)
        layers = [layer.float() if layer is not None else None for layer in layers]
        pose = model.camera_head(layers)[-1]
        depth, confidence = model.depth_head(layers, images=x.float(), patch_start_idx=start)
        extrinsics, _ = pose_encoding_to_extri_intri(pose, (518, 518), build_intrinsics=False)
    ex = extrinsics[0].float().cpu().numpy()
    predicted_centers = -(ex[:, :3, :3].transpose(0, 2, 1) @ ex[:, :3, 3:4])[..., 0]
    known = centers[selected]
    scale, rotation, translation, calibration = anchor_similarity(predicted_centers[:3], known[:3])
    aligned = scale*predicted_centers @ rotation.T+translation
    radius = float(np.median(np.linalg.norm(centers-centers.mean(0), axis=1)))
    center_errors = np.linalg.norm(aligned-known, axis=1)
    orientation_errors = []
    for i, index in enumerate(selected):
        predicted_rotation = rotation @ ex[i, :3, :3].T
        known_rotation = poses[index, :3, :3] @ np.diag([1., -1., -1.])
        cosine = np.clip((np.trace(predicted_rotation.T @ known_rotation)-1)/2, -1, 1)
        orientation_errors.append(float(np.degrees(np.arccos(cosine))))
    depth = depth[0, ..., 0].float().cpu().numpy()*scale
    confidence = confidence[0].float().cpu().numpy()
    coords = coords.numpy()
    grid_y, grid_x = np.mgrid[:518, :518]
    pixels = np.column_stack((grid_x.ravel(), grid_y.ravel()))
    rng = np.random.default_rng(42)
    points, colors, rows = [], [], []
    canvas = Image.new("RGB", (3*320, 8*250), "white"); draw = ImageDraw.Draw(canvas)
    for i, index in enumerate(selected):
        frame = frames[names[index]]
        uv = original_pixels(pixels, coords[i])
        valid = (uv[:,0]>=0)&(uv[:,0]<=frame['w']-1)&(uv[:,1]>=0)&(uv[:,1]<=frame['h']-1)
        valid &= np.isfinite(depth[i].ravel()) & np.isfinite(confidence[i].ravel())
        valid &= (depth[i].ravel()>.0105) & (depth[i].ravel()<10*radius)
        if not valid.any():
            raise RuntimeError("No finite, bounded training-image depths")
        threshold = float(np.quantile(confidence[i].ravel()[valid], .3))
        eligible = np.flatnonzero(valid & (confidence[i].ravel()>=threshold))
        chosen = rng.choice(eligible, min(500,len(eligible)), replace=False)
        points.append(backproject_wriva(uv[chosen], depth[i].ravel()[chosen], frame))
        rgb = images[i].permute(1,2,0).numpy()
        colors.append((rgb.reshape(-1,3)[chosen]*255).round().astype(np.uint8))
        rows.append(dict(image=names[index], source_sha256=hashlib.sha256((pack/names[index]).read_bytes()).hexdigest(),
            depth_quantiles=np.quantile(depth[i].ravel()[valid],[.05,.5,.95]).tolist(),
            valid_fraction=float(valid.mean()), confidence_threshold=threshold, points=len(chosen)))
        labels = ["Training RGB", "Scaled VGGT depth", "Depth confidence"]
        display = [rgb]
        for array in (depth[i], confidence[i]):
            lo, hi = np.quantile(array.ravel()[valid],[.05,.95])
            color = colormaps['viridis'](np.clip((array-lo)/max(hi-lo,1e-8),0,1))[...,:3]
            color[~valid.reshape(518,518)] = 0
            display.append(color)
        for j,array in enumerate(display):
            im=Image.fromarray((array*255).round().astype(np.uint8)).resize((320,226))
            canvas.paste(im,(j*320,i*250+24));draw.text((j*320+4,i*250+5),Path(names[index]).stem+" | "+labels[j],fill='black')
    points, colors = np.concatenate(points), np.concatenate(colors)
    np.savez_compressed(output/'geometry_prior.npz', points=points, colors=colors, depth=depth,
        confidence=confidence, square_original_coordinates=coords, selected_indices=selected,
        known_camera_to_worlds=poses[selected])
    with (output/'training_prior.ply').open('w') as f:
        f.write('ply\nformat ascii 1.0\nelement vertex '+str(len(points))+'\nproperty float x\nproperty float y\nproperty float z\nproperty uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n')
        np.savetxt(f,np.column_stack((points,colors)),fmt=['%.8g','%.8g','%.8g','%d','%d','%d'])
    canvas.save(output/'depth_prior_panels.png')
    result = dict(scope='Training-only geometric-prior feasibility canary; WRIVA cameras retained. No optimization or ground-truth geometry claim.',
        training_images_only=True, reporting_test_scored=False, anchors=[names[i] for i in anchors],
        scale_from_three_training_camera_baselines=scale, calibration=calibration,
        camera_alignment_residuals=center_errors.tolist(), median_camera_disagreement_over_capture_radius=float(np.median(center_errors)/radius),
        orientation_disagreement_degrees=orientation_errors, capture_camera_radius=radius,
        peak_cuda_bytes=torch.cuda.max_memory_allocated(), aggregator_dtype='bfloat16 autocast, fp32 heads',
        rows=rows, references=['https://ojs.aaai.org/index.php/AAAI/article/view/38074',
            'https://openaccess.thecvf.com/content/CVPR2024/html/Li_DNGaussian_Optimizing_Sparse-View_3D_Gaussian_Radiance_Fields_with_Global-Local_Depth_CVPR_2024_paper.html'])
    (output/'RESULTS.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2),flush=True)


if __name__ == '__main__':
    main(Path(sys.argv[1]))
