#!/usr/bin/env python3
"""Preflight and execute one immutable, harmonized Paper 1 renderer cell.

Use --execute only on an allocated GPU. All original packs remain unchanged.
"""
from __future__ import annotations
import argparse
import copy
import datetime
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import time


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def preflight(pack, track):
    from PIL import Image
    import numpy as np
    path = pack / 'transforms.json'
    data = json.loads(path.read_text())
    if 'paper1_normalization' not in data:
        raise ValueError('Require frozen master-reference paper1_normalization metadata')
    frames = data['frames']
    names = [x['file_path'] for x in frames]
    if len(names) != len(set(names)):
        raise ValueError('Duplicate image file paths')
    groups = {}
    for split in ['train', 'val', 'test']:
        key = f'{split}_filenames'
        if key not in data:
            raise ValueError(f'Require explicit {key}')
        if split != 'val' and not data[key]:
            raise ValueError(f'Require nonempty explicit {key}')
        groups[split] = set(data[key])
        if len(groups[split]) != len(data[key]):
            raise ValueError(f'Duplicate {split} filenames')
        if not groups[split] <= set(names):
            raise ValueError(f'Missing {split} cameras')
    if groups['val'] & groups['test']:
        raise ValueError('Validation and test pools overlap')
    overlap = groups['train'] & (groups['val'] | groups['test'])
    if track == 'heldout' and overlap:
        raise ValueError('Held-out evaluation views appear in training')
    if track == 'reconstruction' and not (groups['val'] | groups['test']) <= groups['train']:
        raise ValueError('Reconstruction track must train on every scored/validation view')
    images = []
    for f in frames:
        v = dict(data, **f)
        if v.get('camera_model') not in ['OPENCV', 'PINHOLE']:
            raise ValueError('Expected perspective canonical images')
        if any(float(v.get(k, 0)) != 0 for k in ['k1','k2','k3','k4','p1','p2']):
            raise ValueError('Canonical packs must have zero distortion; prepare once before calibration')
        if any(float(x) != 0 for x in v.get('distortion_params', [])):
            raise ValueError('Nonzero distortion_params')
        path_image = pack / f['file_path']
        with Image.open(path_image) as im:
            if im.mode != 'RGB' or im.size != (v['w'], v['h']):
                raise ValueError(f'RGB or camera grid mismatch: {path_image}')
        pose = np.asarray(f['transform_matrix'], dtype=float)
        if pose.shape != (4,4) or not np.isfinite(pose).all():
            raise ValueError('Invalid camera transform')
        if not np.allclose(pose[3], [0,0,0,1]):
            raise ValueError('Invalid homogeneous camera matrix')
        if not np.isclose(np.linalg.det(pose[:3,:3]), 1., atol=1e-3):
            raise ValueError('Camera rotation must have determinant +1')
        if not np.allclose(pose[:3,:3].T @ pose[:3,:3], np.eye(3), atol=1e-3):
            raise ValueError('Non-orthonormal camera rotation')
        images.append(dict(file_path=f['file_path'], sha256=sha(path_image), width=v['w'], height=v['h']))
    manifest_path = pack / 'split_manifest_paper1_v2.json'
    manifest = json.loads(manifest_path.read_text()) if manifest_path.is_file() else {}
    if manifest and manifest.get('track') != track:
        raise ValueError('Declared split manifest track disagrees with requested track')
    return dict(pack=str(pack), transforms_sha256=sha(path), track=track,
                normalization=data['paper1_normalization'], split_manifest_sha256=sha(manifest_path) if manifest else None,
                counts={k:len(v) for k,v in groups.items()}, train_eval_overlap=len(overlap),
                images=images)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--pack', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--renderer', choices=['nerfacto','splatfacto'], required=True)
    p.add_argument('--track', choices=['reconstruction','heldout'], required=True)
    p.add_argument('--pose-source', choices=['wriva','colmap','vggt'], required=True)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--iterations', type=int, default=30000)
    p.add_argument('--nerf-implementation', choices=['tcnn','torch'], default='tcnn')
    p.add_argument('--execute', action='store_true')
    p.add_argument('--skip-eval', action='store_true')
    p.add_argument('--skip-dreamsim', action='store_true')
    args = p.parse_args()
    args.pack = args.pack.resolve()
    args.output = args.output.resolve()
    report = preflight(args.pack, args.track)
    report.update(renderer=args.renderer, pose_source=args.pose_source, seed=args.seed,
                  iterations=args.iterations, utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
                  runner_sha256=sha(__file__))
    if not args.execute:
        print(json.dumps(report, indent=2))
        return
    if args.output.exists():
        raise SystemExit(f'Refusing existing output directory: {args.output}')
    args.output.mkdir(parents=True)
    (args.output / 'preflight.json').write_text(json.dumps(report, indent=2) + '\n')
    os.environ.setdefault('PYTHONNOUSERSITE', '1')
    os.environ.setdefault('MAX_JOBS','4')
    os.environ.setdefault('TORCH_CUDA_ARCH_LIST','8.0;8.6')
    os.environ.setdefault('TORCH_EXTENSIONS_DIR','/scratch/qzf7nj/wriva/paper1_v2/torch_extensions_cuda128')
    tcnn_prefix=Path(os.environ.get('PAPER1_TCNN_PREFIX', '/scratch/qzf7nj/wriva/paper1_v2/deps_tcnn_cuda128'))
    if (tcnn_prefix/'BUILD_COMPLETE.json').is_file():
        build_ledger=json.loads((tcnn_prefix/'BUILD_COMPLETE.json').read_text())
        for relative,digest in build_ledger['files'].items():
            if sha(tcnn_prefix/relative) != digest:
                raise RuntimeError(f'Native dependency changed after build: {relative}')
        sys.path.insert(0,str(tcnn_prefix))
        os.environ['PYTHONPATH']=str(tcnn_prefix)+os.pathsep+os.environ.get('PYTHONPATH','')
    import torch
    import yaml
    from nerfstudio.configs.method_configs import method_configs
    from nerfstudio.scripts.train import main as ns_train
    if not torch.cuda.is_available():
        raise RuntimeError('GPU allocation required')
    torch.set_num_threads(4)
    if args.renderer == 'nerfacto' and args.nerf_implementation == 'tcnn':
        from nerfstudio.utils.external import TCNN_EXISTS, tcnn_import_exception
        if not TCNN_EXISTS:
            raise RuntimeError(f'Pinned tinycudann backend unavailable; refusing silent fallback: {tcnn_import_exception}')
    config = copy.deepcopy(method_configs[args.renderer])
    config.machine.seed = args.seed
    config.max_num_iterations = args.iterations
    config.output_dir = args.output / 'training'
    config.experiment_name = f'paper1_v2_{args.pose_source}_{args.track}_s{args.seed}'
    config.timestamp = 'fixed'
    config.vis = 'tensorboard'
    config.viewer.quit_on_train_completion = True
    config.steps_per_eval_batch = 1000000000
    config.steps_per_eval_image = 1000000000
    config.steps_per_eval_all_images = 1000000000
    config.steps_per_save = args.iterations
    config.pipeline.model.camera_optimizer.mode = 'off'
    config.pipeline.model.background_color = 'black'
    parser = config.pipeline.datamanager.dataparser
    parser.data = args.pack
    parser.downscale_factor = 1
    parser.load_3D_points = False
    # Alignment and normalization must be materialized in transforms.json once,
    # never recomputed separately for budgets, renderer or successful registrations.
    parser.orientation_method = 'none'
    parser.center_method = 'none'
    parser.auto_scale_poses = False
    parser.scale_factor = 1.0
    parser.scene_scale = 1.0
    config.pipeline.datamanager.camera_res_scale_factor = 1.0
    if args.renderer == 'nerfacto':
        config.pipeline.model.enable_collider = False
        config.pipeline.model.implementation = args.nerf_implementation
        from nerfstudio.models.nerfacto import NerfactoModel
        original_nerf_populate = NerfactoModel.populate_modules
        def populate_nerf(self):
            original_nerf_populate(self)
            native={name:type(module).__module__+'.'+type(module).__name__
                    for name,module in self.named_modules()
                    if type(module).__module__.startswith('tinycudann')}
            if args.nerf_implementation == 'tcnn' and 'field.mlp_base.model' not in native:
                raise RuntimeError('Nerfacto density field is not backed by requested native tinycudann')
            ledger=dict(requested=args.nerf_implementation,native_modules=native,
                        density_module=type(self.field.mlp_base.model).__module__+'.'+type(self.field.mlp_base.model).__name__)
            (args.output/'runtime_backend.json').write_text(json.dumps(ledger,indent=2)+'\n')
        NerfactoModel.populate_modules = populate_nerf
    else:
        model = config.pipeline.model
        for key, value in dict(random_init=True, num_random=50000, random_scale=3.0,
                               cull_alpha_thresh=0.1, cull_scale_thresh=0.5,
                               densify_grad_thresh=0.0008, densify_size_thresh=0.01,
                               warmup_length=500, refine_every=100, reset_alpha_every=30,
                               stop_split_at=15000, stop_screen_size_at=4000,
                               num_downscales=2, resolution_schedule=3000,
                               use_absgrad=True, cull_screen_size=0.15,
                               split_screen_size=0.05, n_split_samples=2).items():
            setattr(model, key, value)
        config.pipeline.datamanager.cache_images = 'cpu'
        config.pipeline.datamanager.cache_images_type = 'float32'
        config.pipeline.datamanager.train_cameras_sampling_seed = args.seed
        # Dedicated model-local RNG guarantees identical initialization across
        # calibration sources even if data managers consume different RNG draws.
        from nerfstudio.models.splatfacto import SplatfactoModel
        original_populate = SplatfactoModel.populate_modules
        def populate(self):
            with torch.random.fork_rng():
                torch.manual_seed(args.seed)
                original_populate(self)
            arrays = {k:v.detach().cpu().contiguous().numpy() for k,v in self.gauss_params.items()}
            ledger = dict(mode='explicit_random', seed=args.seed, count=len(arrays['means']),
                          random_scale=model.random_scale,
                          parameters_sha256={k:hashlib.sha256(v.tobytes()).hexdigest() for k,v in arrays.items()},
                          seed_points_available=self.seed_points is not None)
            (args.output / 'initialization.json').write_text(json.dumps(ledger, indent=2)+'\n')
        SplatfactoModel.populate_modules = populate
    packages = {}
    for name in ['nerfstudio','torch','torchvision','gsplat','tinycudann','numpy','opencv-python','Pillow','torchmetrics','dreamsim']:
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = None
    sources = {}
    import nerfstudio.models.splatfacto as sm
    import nerfstudio.models.nerfacto as nm
    import nerfstudio.data.datamanagers.full_images_datamanager as fm
    for module in [sm,nm,fm]:
        sources[module.__name__] = dict(path=module.__file__, sha256=sha(module.__file__))
    nvcc_version=subprocess.check_output(['nvcc','--version'],text=True).strip()
    compiler_version=subprocess.check_output(['g++','--version'],text=True).splitlines()[0]
    environment = dict(python=sys.version, platform=platform.platform(), packages=packages,
                       nvcc_version=nvcc_version,compiler_version=compiler_version,
                       torch_extensions_dir=os.environ['TORCH_EXTENSIONS_DIR'],cuda_arch_list=os.environ['TORCH_CUDA_ARCH_LIST'],
                       gpu=torch.cuda.get_device_name(), cuda=torch.version.cuda, sources=sources,
                       nerf_implementation=args.nerf_implementation if args.renderer=='nerfacto' else None,
                       tcnn_build=json.loads((tcnn_prefix/'BUILD_COMPLETE.json').read_text()) if (tcnn_prefix/'BUILD_COMPLETE.json').is_file() else None,
                       slurm_job_id=os.environ.get('SLURM_JOB_ID'), slurm_array_task_id=os.environ.get('SLURM_ARRAY_TASK_ID'),
                       requested_config_sha256=None)
    config_path = args.output / 'requested_config.yml'
    config_path.write_text(yaml.dump(config))
    environment['requested_config_sha256'] = sha(config_path)
    (args.output / 'environment.json').write_text(json.dumps(environment, indent=2)+'\n')
    start = time.monotonic()
    ns_train(config)
    configs = list((args.output / 'training').glob('**/config.yml'))
    if len(configs) != 1:
        raise RuntimeError(f'Expected one config, got {configs}')
    completion = dict(training_seconds=time.monotonic()-start, config=str(configs[0]),
                      config_sha256=sha(configs[0]), peak_gpu_memory_bytes=torch.cuda.max_memory_allocated())
    (args.output / 'training_complete.json').write_text(json.dumps(completion, indent=2)+'\n')
    if not args.skip_eval:
        import gc
        gc.collect()
        torch.cuda.empty_cache()
        subprocess.run([sys.executable, str(Path(__file__).with_name('paper1_v2_evaluate.py')),
                        '--config', str(configs[0]), '--output', str(args.output / 'evaluation')], check=True)
        if not args.skip_dreamsim:
            dream_python = Path(os.environ.get('PAPER1_DREAMSIM_PYTHON', '/scratch/qzf7nj/conda/envs/fsgr_dreamsim_recovery/bin/python'))
            if not dream_python.is_file():
                raise RuntimeError(f'Missing pinned DreamSim environment: {dream_python}')
            subprocess.run([str(dream_python), str(Path(__file__).with_name('paper1_v2_dreamsim.py')),
                            '--evaluation', str(args.output/'evaluation')], check=True)

if __name__ == '__main__':
    main()
