"""Matched RGB/depth/opacity sweeps between observed cameras; diagnostics only.

No training, test-view optimization or ground-truth geometry is introduced.
The path stays between observed camera anchors rather than inventing a360 orbit.
"""
import argparse
import gc
import hashlib
import html
import json
from pathlib import Path
import subprocess

import numpy as np
import torch
import imageio_ffmpeg


class Video:
    def __init__(self, path, width, height):
        self.log = path.with_suffix(".ffmpeg.log").open("w")
        self.process = subprocess.Popen([
            imageio_ffmpeg.get_ffmpeg_exe(), "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
            "-s", f"{width}x{height}", "-r", "10", "-i", "-", "-an", "-c:v", "libx264",
            "-crf", "18", "-threads", "1", "-pix_fmt", "yuv420p", str(path)], stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL, stderr=self.log)

    def add(self, rgb):
        self.process.stdin.write(np.ascontiguousarray(rgb).tobytes())

    def close(self):
        self.process.stdin.close()
        result = self.process.wait(timeout=60)
        self.log.close()
        if result:
            raise RuntimeError("ffmpeg failed; see its artifact log")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--study-run", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--arms", nargs="+", help="Render only these arms, plus the frozen base")
    args = p.parse_args()
    subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-version"], check=True,
                   stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    if args.output.exists():
        raise RuntimeError("Refusing to overwrite camera sweep")
    args.output.mkdir(parents=True)
    spec = json.loads((args.study_run / "spec.json").read_text())
    dirs = {arm:Path(spec.get("reference_arms", {}).get(arm, args.study_run / arm)) for arm in spec["arms"]}
    if args.arms:
        if any(arm not in dirs for arm in args.arms):
            raise ValueError("Requested sweep arm is absent from the study")
        dirs = {arm:dirs[arm] for arm in args.arms}
    configurations = {"frozen_base": (Path(spec["config"]), 29999)}
    for arm, directory in dirs.items():
        explicit = spec.get("render_configurations", {}).get(arm)
        if explicit:
            configurations[arm] = (Path(explicit['config']), int(explicit['step']))
        else:
            matches = list((directory / "native_output").rglob("config.yml"))
            if len(matches) != 1:
                raise RuntimeError("Missing or ambiguous completed config: " + arm)
            configurations[arm] = (matches[0], 29999 + int(spec.get("steps", 300)))
    from nerfstudio.utils.eval_utils import eval_setup
    from nerfstudio.cameras.cameras import Cameras
    from nerfstudio.cameras.camera_utils import get_interpolated_poses_many
    from PIL import Image
    from matplotlib import colormaps
    torch.set_num_threads(4)
    path = None
    anchors = None
    anchor_matrices = None
    depth_range = None
    records = {}
    for name, (config_path, step) in configurations.items():
        def configure(config):
            # Saved continuation configs still carry the old resume load_step;
            # eval_setup resets load_dir to this config's own checkpoint dir.
            config.load_step = step
            return config
        _, pipeline, checkpoint, loaded_step = eval_setup(config_path, test_mode="val", update_config_callback=configure)
        if loaded_step != step:
            raise RuntimeError("Wrong checkpoint rendered")
        pipeline.eval()
        model = pipeline.model
        cameras = pipeline.datamanager.train_dataset.cameras
        if anchors is None:
            anchors = np.linspace(0, len(cameras)-1, 9).round().astype(int).tolist()
            anchor_matrices = cameras.camera_to_worlds[anchors].cpu()
            poses, ks = get_interpolated_poses_many(anchor_matrices, cameras.get_intrinsics_matrices()[anchors].cpu(),
                                                   steps_per_transition=12, order_poses=False)
            path = Cameras(camera_to_worlds=poses, fx=ks[:,0,0], fy=ks[:,1,1], cx=ks[:,0,2], cy=ks[:,1,2],
                           width=int(cameras.width[0]), height=int(cameras.height[0]), camera_type=cameras.camera_type[0])
            path.rescale_output_resolution(.5)
            # H264 requires even dimensions. Preserve every model's same camera.
            path.width = path.width - path.width.remainder(2)
            path.height = path.height - path.height.remainder(2)
            path_json = dict(anchor_training_indices=anchors, anchor_images=[str(pipeline.datamanager.train_dataset.image_filenames[i]) for i in anchors],
                             camera_to_worlds=path.camera_to_worlds.tolist(), intrinsics=path.get_intrinsics_matrices().tolist(),
                             width=int(path.width[0]), height=int(path.height[0]), fps=10,
                             note="Interpolated observed-camera sweep, not ground-truth novel-view evaluation or a complete360 orbit")
            (args.output / "camera_path.json").write_text(json.dumps(path_json, indent=2) + "\n")
        elif not torch.allclose(cameras.camera_to_worlds[anchors].cpu(), anchor_matrices, atol=1e-7, rtol=0):
            raise RuntimeError("Scene coordinate system changed between methods")
        directory = args.output / name
        directory.mkdir()
        rendered = []
        with torch.no_grad():
            for i in range(len(path)):
                output = model.get_outputs_for_camera(path[i:i+1].to(pipeline.device))
                rgb = output["rgb"].clamp(0,1).cpu().numpy()
                depth = output["depth"].squeeze(-1).cpu().numpy()
                alpha = output["accumulation"].squeeze(-1).clamp(0,1).cpu().numpy()
                if not all(np.isfinite(x).all() for x in (rgb, depth, alpha)):
                    raise FloatingPointError("Nonfinite camera-path output")
                rendered.append((rgb, depth, alpha))
        if depth_range is None:
            values = np.concatenate([d[a>.1].ravel() for _,d,a in rendered if np.any(a>.1)])
            depth_range = np.quantile(values, [.05,.95]).tolist()
            if depth_range[1] <= depth_range[0]:
                raise RuntimeError("Degenerate base depth display range")
        width, height = int(path.width[0]), int(path.height[0])
        videos = [Video(directory / (label+".mp4"), width, height) for label in ("rgb","depth","opacity")]
        contact = set(np.linspace(0,len(path)-1,6).round().astype(int).tolist())
        try:
            for i,(rgb,depth,alpha) in enumerate(rendered):
                rgb8 = np.round(rgb*255).astype(np.uint8)
                z = np.clip((depth-depth_range[0])/(depth_range[1]-depth_range[0]),0,1)
                colors = colormaps["viridis"](z)[...,:3]
                colors[alpha<=.1] = 0
                depth8 = np.round(colors*255).astype(np.uint8)
                alpha8 = np.repeat(np.round(alpha[...,None]*255).astype(np.uint8),3,axis=-1)
                for video, array in zip(videos,(rgb8,depth8,alpha8)):
                    video.add(array)
                if i in contact:
                    Image.fromarray(rgb8).save(directory / f"rgb_{i:03d}.png")
                    Image.fromarray(depth8).save(directory / f"depth_{i:03d}.png")
                    np.savez_compressed(directory / f"geometry_{i:03d}.npz", depth=depth, opacity=alpha)
        finally:
            for video in videos:
                video.close()
        scales = model.scales.detach().exp()
        anisotropy = scales.max(dim=-1).values / scales.min(dim=-1).values.clamp_min(1e-12)
        records[name] = dict(checkpoint=str(checkpoint), step=step, frames=len(path),
            gpu=torch.cuda.get_device_name(), gaussians=int(model.num_points),
            median_anisotropy=float(anisotropy.median()), p95_anisotropy=float(torch.quantile(anisotropy,.95)),
            note="Primitive-shape statistics are diagnostics, not geometry-accuracy metrics.")
        del pipeline, model, rendered
        gc.collect()
        torch.cuda.empty_cache()
    camera_hash = hashlib.sha256((args.output / "camera_path.json").read_bytes()).hexdigest()
    (args.output / "manifest.json").write_text(json.dumps(dict(camera_path_sha256=camera_hash,
        shared_depth_display_range=depth_range, records=records, geometry_ground_truth_available=False),indent=2)+"\n")
    cells = []
    for name in records:
        videos = ''.join(f'<figure><figcaption>{kind}</figcaption><video controls loop muted preload="metadata" src="{name}/{kind}.mp4"></video></figure>' for kind in ("rgb","depth","opacity"))
        cells.append('<section><h2>'+html.escape(name)+'</h2><div class="grid">'+videos+'</div></section>')
    document = '<!doctype html><html><meta charset="utf-8"><title>Matched scene sweeps</title><style>body{font:16px system-ui;margin:24px}.grid{display:grid;grid-template-columns:repeat(3,1fr);gap:12px}figure{margin:0}video{width:100%}</style><h1>Matched scene sweeps</h1><p>Same interpolated camera path and intrinsics for every model. RGB, depth and opacity are shown separately. Depth uses one shared display range from the frozen base. No ground truth exists for interpolated views, so these clips diagnose artifacts and do not establish an accuracy improvement.</p><button onclick="document.querySelectorAll(\'video\').forEach(v=>{v.currentTime=0;v.play()})">Play all from start</button>' + ''.join(cells) + '</html>'
    (args.output / "index.html").write_text(document)
    print(args.output / "index.html", flush=True)


if __name__ == "__main__":
    main()
