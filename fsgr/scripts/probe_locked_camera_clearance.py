"""Validate a frozen training-camera opacity mask on preregistered checkpoints."""
import argparse
import gc
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from nerfstudio.utils.eval_utils import eval_setup
from torchmetrics.functional.image import peak_signal_noise_ratio, structural_similarity_index_measure
from torchmetrics.image.lpip import LearnedPerceptualImagePatchSimilarity
from fsgr.research.camera_clearance import normalized_camera_distance


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def hashes(model):
    return {key: hashlib.sha256(value.detach().cpu().numpy().tobytes()).hexdigest()
            for key, value in model.gauss_params.items()}


def main(run):
    spec = json.loads((run / 'spec.json').read_text())
    for filename, digest in spec['source_sha256'].items():
        if sha(run / 'source' / filename) != digest:
            raise RuntimeError('Frozen diagnostic source changed')
    if torch.cuda.get_device_name() != 'NVIDIA RTX A6000':
        raise RuntimeError('Locked diagnostic requires A6000')
    torch.set_num_threads(4)
    for case in spec['cases']:
        for filename, digest in case['input_sha256'].items():
            if sha(filename) != digest:
                raise RuntimeError('Preregistered diagnostic input changed')
        directory = run / case['name']
        directory.mkdir()

        def configure(config):
            config.load_step = 29999
            return config

        _, pipeline, checkpoint, step = eval_setup(Path(case['config']), test_mode='val', update_config_callback=configure)
        if step != 29999:
            raise RuntimeError('Wrong frozen checkpoint')
        pipeline.eval()
        model, dm = pipeline.model, pipeline.datamanager
        before, original = hashes(model), model.opacities.detach().clone()
        teacher = Path(case['depth_cache'])
        index = json.loads((teacher / 'index.json').read_text())
        names = [Path(path).stem for path in dm.train_dataset.image_filenames]
        if not index['training_only'] or set(names) != set(index['entries']):
            raise RuntimeError('Camera radii require exactly the training images')
        pack = Path(dm.config.dataparser.data)
        if sha(pack / 'transforms.json') != index['transforms_sha256']:
            raise RuntimeError('Teacher camera/split mismatch')
        scales = []
        for stem in names:
            entry = index['entries'][stem]
            path = teacher / entry['npz']
            if sha(path) != entry['sha256'] or sha(pack / entry['image']) != entry['source_sha256']:
                raise RuntimeError('Teacher target or input image changed')
            with np.load(path) as data:
                mask = data['mask'].astype(bool) & np.isfinite(data['depth']) & (data['depth'] > 0) & (data['confidence'] > 1)
                if mask.sum() < 100:
                    raise RuntimeError('Insufficient trusted pixels for a camera radius')
                scales.append(float(np.quantile(data['depth'][mask], .05)))
        centers = dm.train_dataset.cameras.camera_to_worlds[:, :3, 3].to(model.means)
        prior_scales = torch.as_tensor(scales, device=model.means.device, dtype=model.means.dtype)
        with torch.no_grad():
            score = normalized_camera_distance(model.means, centers, prior_scales)
        lpips = LearnedPerceptualImagePatchSimilarity(net_type='alex', normalize=True).to(pipeline.device)
        try:
            with torch.no_grad():
                for label, fraction in [('frozen', 0.), ('empty25', .25)]:
                    mask = score < fraction
                    model.opacities.copy_(original)
                    model.opacities[mask] = -30
                    out = directory / label
                    pairs = out / 'pairs'
                    pairs.mkdir(parents=True)
                    np.save(out / 'suppressed_indices.npy', torch.where(mask)[0].cpu().numpy())
                    rows = []
                    for i, (camera, batch) in enumerate(dm.fixed_indices_eval_dataloader):
                        rgb = model.get_outputs_for_camera(camera.to(pipeline.device))['rgb'].float().clamp(0, 1)
                        gt = batch['image'].to(rgb)
                        path = Path(dm.eval_dataset.image_filenames[int(batch.get('image_idx', i))])
                        canonical = torch.from_numpy(np.asarray(Image.open(path).convert('RGB')).copy()).to(rgb) / 255
                        if rgb.shape != canonical.shape or not torch.allclose(gt, canonical, atol=1e-7, rtol=0):
                            raise RuntimeError('Validation pixels or dimensions changed')
                        a, b = rgb.permute(2, 0, 1)[None], gt.permute(2, 0, 1)[None]
                        lpips.reset()
                        row = dict(image_stem=path.stem, source_sha256=sha(path),
                                   psnr=float(peak_signal_noise_ratio(a, b, data_range=1.)),
                                   ssim=float(structural_similarity_index_measure(a, b, data_range=1.)), lpips=float(lpips(a, b)))
                        for prefix, value in [('gt', gt), ('pred', rgb)]:
                            target = pairs / f'{prefix}_{path.stem}.png'
                            Image.fromarray((value.cpu().numpy() * 255).round().astype(np.uint8)).save(target)
                            row['ground_truth_sha256' if prefix == 'gt' else 'prediction_sha256'] = sha(target)
                        rows.append(row)
                    metrics = dict(split='validation', step=step, checkpoint=str(checkpoint), num_images=len(rows), per_image=rows,
                                   aggregate={key: float(np.mean([row[key] for row in rows])) for key in ['psnr', 'ssim', 'lpips']},
                                   suppressed_gaussians=int(mask.sum()), total_gaussians=int(model.num_points), opacity_mask_only=True,
                                   geometry_support_guard=False, radius_fraction=fraction, training_images=names,
                                   teacher_cache_index_sha256=sha(teacher / 'index.json'),
                                   reporting_test_scored=False, optimizer_updates=0)
                    (out / 'metrics.json').write_text(json.dumps(metrics, indent=2) + '\n')
                    print(case['name'], label, metrics['aggregate'], flush=True)
        finally:
            with torch.no_grad():
                model.opacities.copy_(original)
        if before != hashes(model):
            raise RuntimeError('Original field changed')
        (directory / 'FROZEN_AUDIT.json').write_text(json.dumps(dict(parameters_unchanged=True, parameter_sha256=before,
            optimizer_updates=0, training_prior_only=True, reporting_test_scored=False), indent=2) + '\n')
        del pipeline, model, dm, score, centers, prior_scales, lpips
        gc.collect()
        torch.cuda.empty_cache()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('run', type=Path)
    main(parser.parse_args().run.resolve())
