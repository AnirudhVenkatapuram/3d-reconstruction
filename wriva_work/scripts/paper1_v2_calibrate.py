#!/usr/bin/env python3
"""Fresh calibration on canonical RGB; export one solution for both renderer tracks.

COLMAP maps all budget-available images with zero-distortion PINHOLE cameras.
VGGT runs its feedforward camera head, without depth, tracking, or BA. Both are
globally Sim(3)-aligned to the common WRIVA frame using non-evaluation support
camera centers only. This alignment fixes gauge; it does not correct each pose.
No source images, old calibration, or old results are modified.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback

import numpy as np


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def dump(path, data):
    Path(path).write_text(json.dumps(data, indent=2, allow_nan=False) + '\n')


def validate_pair(source, other):
    if source['frames'] != other['frames'] or source['test_filenames'] != other['test_filenames'] or source['val_filenames'] != other['val_filenames']:
        raise ValueError('Paired tracks must share exact camera/image bundle and validation/scoring identities')
    reference = {f['file_path']: f for f in source['frames']}
    if len(reference) != len(source['frames']):
        raise ValueError('Duplicate frame identities')
    support = set(other['train_filenames'])
    evaluation = set(source['test_filenames']) | set(source['val_filenames'])
    if support & evaluation or support | evaluation != set(reference):
        raise ValueError('Held-out support must partition available bundle with fixed evaluation views')
    if set(source['train_filenames']) != set(reference):
        raise ValueError('Reconstruction must train on every available scoring/validation/support image')
    for name, frame in reference.items():
        if Path(name).parent != Path('images'):
            raise ValueError('Expected flat relative images/filename identities')
        matrix = np.asarray(frame['transform_matrix'], dtype=float)
        if matrix.shape != (4, 4) or not np.isfinite(matrix).all():
            raise ValueError(f'Invalid camera matrix {name}')
        if any(abs(float(frame.get(k, source.get(k, 0)))) > 1e-12 for k in ['k1', 'k2', 'k3', 'k4', 'p1', 'p2']):
            raise ValueError('Calibration requires pre-undistorted, zero-distortion canonical RGBs')
    return reference, support


def native_intrinsics(square_intrinsics, coordinates, width, height, resolution=518):
    """Undo official loader's square padding/resize on the native pixel grid."""
    ratio = max(width, height) / resolution
    k = np.array(square_intrinsics, dtype=float, copy=True)
    k[:2] *= ratio
    k[0, 2] -= float(coordinates[0]) * ratio
    k[1, 2] -= float(coordinates[1]) * ratio
    return k


def align_centers(estimated, reference, support):
    paired = sorted(set(estimated) & set(reference) & set(support))
    if len(paired) < 3:
        raise ValueError('Fewer than three registered support cameras for gauge alignment')
    x = np.array([estimated[n]['transform_matrix'] for n in paired])[:, :3, 3]
    y = np.array([reference[n]['transform_matrix'] for n in paired])[:, :3, 3]
    xc, yc = x - x.mean(0), y - y.mean(0)
    if not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError('Non-finite camera centers')
    if np.linalg.matrix_rank(xc) < 2 or np.linalg.matrix_rank(yc) < 2:
        raise ValueError('Collinear/coincident camera centers cannot uniquely fix rotation gauge')
    variance = float((xc * xc).sum() / len(x))
    if variance < 1e-12:
        raise ValueError('Degenerate estimated camera-center variance')
    u, singular, vt = np.linalg.svd(yc.T @ xc / len(x))
    sign = np.ones(3)
    sign[-1] = -1.0 if np.linalg.det(u @ vt) < 0 else 1.0
    rotation = u @ np.diag(sign) @ vt
    scale = float((singular * sign).sum() / variance)
    translation = y.mean(0) - scale * rotation @ x.mean(0)
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError('Invalid alignment scale')
    aligned = copy.deepcopy(estimated)
    for frame in aligned.values():
        matrix = np.asarray(frame['transform_matrix'], dtype=float)
        matrix[:3, :3] = rotation @ matrix[:3, :3]
        matrix[:3, 3] = scale * rotation @ matrix[:3, 3] + translation
        frame['transform_matrix'] = matrix.tolist()
    error = np.array([aligned[n]['transform_matrix'] for n in paired])[:, :3, 3] - y
    return aligned, dict(rule='Umeyama positive-scale Sim3, non-evaluation support centers only',
                         alignment_filenames=paired, scale=scale, rotation=rotation.tolist(),
                         translation=translation.tolist(), covariance_singular_values=singular.tolist(),
                         reference_center_rank=int(np.linalg.matrix_rank(yc)),
                         support_center_rmse_normalized=float(np.sqrt((error * error).sum(1).mean())))


def colmap(args, images, reference):
    import pycolmap
    root = args.output / 'sfm'
    root.mkdir()
    db, sparse = root / 'database.db', root / 'sparse'
    sparse.mkdir()
    pycolmap.extract_features(str(db), str(images), camera_mode=pycolmap.CameraMode.PER_IMAGE,
        camera_model='PINHOLE', sift_options={'max_num_features': 8192, 'max_image_size': 1600,
            'num_threads': args.threads, 'first_octave': 0}, device=pycolmap.Device.cpu)
    pycolmap.match_exhaustive(str(db), sift_options={'num_threads': args.threads}, device=pycolmap.Device.cpu)
    options = pycolmap.IncrementalPipelineOptions()
    options.num_threads = args.threads
    options.ba_refine_extra_params = False
    models = pycolmap.incremental_mapping(str(db), str(images), str(sparse), options=options)
    if not models:
        raise RuntimeError('COLMAP produced no reconstruction')
    best = max(models, key=lambda k: models[k].num_reg_images())
    rec = models[best]
    result = {}
    for image in rec.images.values():
        path = f'images/{Path(image.name).name}'
        if path not in reference:
            raise ValueError(f'Unexpected registered image {path}')
        frame = copy.deepcopy(reference[path])
        camera = rec.cameras[image.camera_id]
        if camera.model != pycolmap.CameraModelId.PINHOLE:
            raise ValueError(f'Unexpected COLMAP camera model: {camera.model}')
        k = camera.calibration_matrix()
        w2c = np.eye(4)
        w2c[:3] = image.cam_from_world.matrix()
        frame.update(transform_matrix=(np.linalg.inv(w2c) @ np.diag([1., -1., -1., 1.])).tolist(),
                     fl_x=float(k[0, 0]), fl_y=float(k[1, 1]), cx=float(k[0, 2]), cy=float(k[1, 2]))
        result[path] = frame
    return result, dict(package_version=pycolmap.__version__, mapper='incremental',
        camera_model='PINHOLE', camera_mode='PER_IMAGE', feature_max_count=8192, first_octave=0,
        mapper_options=options.summary(), default_initialization='COLMAP focal heuristic; no WRIVA intrinsics provided',
        feature_max_image_size=1600, component_registered_counts={str(k): r.num_reg_images() for k, r in models.items()},
        selected_component=int(best), selected_registered_count=rec.num_reg_images(),
        available_count=len(reference), depth_or_sparse_points_used_for_renderer_initialization=False)


def vggt(args, images, reference):
    sys.path.insert(0, str(args.vggt_repo))
    import torch
    from vggt.models.vggt import VGGT
    from vggt.utils.load_fn import load_and_preprocess_images_square
    from vggt.utils.pose_enc import pose_encoding_to_extri_intri
    if not torch.cuda.is_available():
        raise RuntimeError('VGGT requires an allocated GPU')
    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)
    model = VGGT(enable_point=False, enable_depth=False, enable_track=False)
    state = torch.load(args.vggt_weights, map_location='cpu', weights_only=True, mmap=True)
    state = {k: v for k, v in state.items() if k.startswith(('aggregator.', 'camera_head.'))}
    model.load_state_dict(state, strict=True)
    del state
    # Camera head consumes only the final layer. Cache control changes memory
    # retention, not attention or numerical camera predictions.
    model.aggregator.cached_layer_indices = {model.aggregator.depth - 1}
    model.eval().to('cuda')
    paths = sorted(reference)
    # The official square loader returns the exact native-image padding map.
    tensor, coordinates = load_and_preprocess_images_square([str(images.parent / n) for n in paths], 518)
    tensor = tensor.to('cuda').unsqueeze(0)
    dtype = torch.bfloat16 if torch.cuda.get_device_capability()[0] >= 8 else torch.float16
    start = time.monotonic()
    torch.cuda.reset_peak_memory_stats()
    with torch.inference_mode(), torch.autocast('cuda', dtype=dtype):
        tokens, _ = model.aggregator(tensor)
    # Match official VGGT.forward: camera head and pose decoding in float32.
    with torch.inference_mode(), torch.autocast('cuda', enabled=False):
        tokens[-1] = tokens[-1].float()
        pose = model.camera_head(tokens)[-1]
        extrinsic, intrinsic = pose_encoding_to_extri_intri(pose, tensor.shape[-2:])
    extrinsic = extrinsic[0].float().cpu().numpy()
    intrinsic = intrinsic[0].float().cpu().numpy()
    coords = coordinates.numpy()
    result = {}
    for idx, name in enumerate(paths):
        frame = copy.deepcopy(reference[name])
        k = native_intrinsics(intrinsic[idx], coords[idx], frame['w'], frame['h'])
        w2c = np.eye(4)
        w2c[:3] = extrinsic[idx]
        frame.update(transform_matrix=(np.linalg.inv(w2c) @ np.diag([1., -1., -1., 1.])).tolist(),
                     fl_x=float(k[0, 0]), fl_y=float(k[1, 1]), cx=float(k[0, 2]), cy=float(k[1, 2]))
        result[name] = frame
    try:
        commit = subprocess.check_output(['git', '-C', str(args.vggt_repo), 'rev-parse', 'HEAD'], text=True).strip()
    except subprocess.CalledProcessError:
        commit = None
    modules = [sys.modules[n] for n in ['vggt.models.aggregator', 'vggt.heads.camera_head', 'vggt.utils.load_fn', 'vggt.utils.pose_enc']]
    return result, dict(inference='VGGT feedforward aggregator+camera head; no depth/points/tracking/BA',
        input_resolution=[518, 518], input_order=paths, image_padding='native center-pad black then bicubic square resize',
        precision=dict(aggregator=str(dtype), camera_head='float32'), retained_aggregator_layers=[model.aggregator.depth - 1],
        intrinsic_unprojection='undo square resize and padding, preserve predicted principal point',
        weights_path=str(args.vggt_weights), weights_sha256=sha(args.vggt_weights),
        repo=str(args.vggt_repo), repo_commit=commit,
        source_sha256={m.__name__: sha(m.__file__) for m in modules},
        torch_version=torch.__version__, cuda=torch.version.cuda, gpu=torch.cuda.get_device_name(),
        inference_seconds=time.monotonic()-start, peak_gpu_memory_bytes=torch.cuda.max_memory_allocated())


def export_track(output, track, source, aligned, alignment, pose_source):
    out = output / track
    out.mkdir()
    (out / 'images').symlink_to(output / 'images', target_is_directory=True)
    data = copy.deepcopy(source)
    data['frames'] = [aligned[n] for n in sorted(aligned)]
    dropped = {}
    designated = {key: list(data[key]) for key in ['train_filenames', 'val_filenames', 'test_filenames']}
    for key in designated:
        dropped[key] = [n for n in data[key] if n not in aligned]
        data[key] = [n for n in data[key] if n in aligned]
    data.update(pose_source=pose_source, source_calibration=str(output), calibration_alignment=alignment,
                missing_registration=dropped, designated_filenames=designated)
    dump(out / 'transforms.json', data)
    coverage = dict(designated_filenames=designated, registered_filenames={k: data[k] for k in designated},
                    unavailable_filenames=dropped, designated_scoring_count=len(designated['test_filenames']),
                    available_scoring_count=len(data['test_filenames']),
                    scoring_coverage=len(data['test_filenames']) / len(designated['test_filenames']),
                    quality_metric_policy='conditional on available scoring views; always report original designated denominator')
    dump(out / 'coverage.json', coverage)
    return dict(pack=str(out), transforms_sha256=sha(out / 'transforms.json'),
                counts={k: len(data[k]) for k in designated}, missing_registration=dropped, coverage=coverage,
                runnable=all(data[k] for k in designated))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--pack', type=Path, required=True, help='Reconstruction split pack')
    p.add_argument('--heldout-pack', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--pose-source', choices=['colmap', 'vggt'], required=True)
    p.add_argument('--threads', type=int, default=8)
    p.add_argument('--vggt-repo', type=Path, default=Path('/scratch/qzf7nj/vggt'))
    p.add_argument('--vggt-weights', type=Path, default=Path('/home/qzf7nj/.cache/torch/hub/checkpoints/model.pt'))
    args = p.parse_args()
    args.pack, args.heldout_pack, args.output = (x.resolve() for x in (args.pack, args.heldout_pack, args.output))
    if args.output.exists():
        raise SystemExit(f'Refusing existing calibration output {args.output}')
    args.output.mkdir(parents=True)
    source = json.loads((args.pack / 'transforms.json').read_text())
    other = json.loads((args.heldout_pack / 'transforms.json').read_text())
    reference, support = validate_pair(source, other)
    image_dir = args.output / 'images'
    image_dir.mkdir()
    started = time.monotonic()
    try:
        for name in reference:
            image = (args.pack / name).resolve(strict=True)
            if sha(image) != sha(args.heldout_pack / name):
                raise ValueError(f'Paired RGB pixels differ: {name}')
            (image_dir / Path(name).name).symlink_to(image)
        dump(args.output / 'calibration_started.json', dict(pose_source=args.pose_source,
             available_count=len(reference), support_count=len(support), slurm_job_id=os.environ.get('SLURM_JOB_ID'),
             slurm_array_task_id=os.environ.get('SLURM_ARRAY_TASK_ID'), runner_sha256=sha(__file__)))
        raw, metadata = (colmap if args.pose_source == 'colmap' else vggt)(args, image_dir, reference)
        dump(args.output / 'estimated_raw_cameras.json', dict(frames=list(raw.values())))
        aligned, alignment = align_centers(raw, reference, support)
        exports = {}
        for track, data in [('reconstruction', source), ('heldout', other)]:
            exports[track] = export_track(args.output, track, data, aligned, alignment, args.pose_source)
        result = dict(status='complete', pose_source=args.pose_source, source_pack=str(args.pack),
            source_transforms_sha256=sha(args.pack / 'transforms.json'),
            heldout_source_sha256=sha(args.heldout_pack / 'transforms.json'),
            calibration_information='same support+validation+scored RGB bundle for both renderer tracks',
            available_filenames=sorted(reference), registered_filenames=sorted(aligned),
            metadata=metadata, alignment=alignment, exports=exports,
            total_seconds=time.monotonic()-started, runner_sha256=sha(__file__),
            slurm_job_id=os.environ.get('SLURM_JOB_ID'))
        dump(args.output / 'calibration_complete.json', result)
        print(json.dumps(result, indent=2))
    except Exception as exc:
        dump(args.output / 'calibration_failed.json', dict(status='failed', error=repr(exc),
             traceback=traceback.format_exc(), slurm_job_id=os.environ.get('SLURM_JOB_ID'),
             slurm_array_task_id=os.environ.get('SLURM_ARRAY_TASK_ID'),
             elapsed_seconds=time.monotonic()-started, runner_sha256=sha(__file__)))
        raise


if __name__ == '__main__':
    main()
