"""Native Splatfacto controls: random, geometric, and geometric+RGB initialization."""
from pathlib import Path
import argparse,hashlib,json,runpy,sys


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    p=argparse.ArgumentParser();p.add_argument('--run-dir',type=Path,required=True)
    p.add_argument('--arm',choices=['native_rgb','prior_geometry','prior_geometry_rgb'],required=True)
    p.add_argument('--canary',action='store_true');args=p.parse_args()
    run=args.run_dir.resolve();spec=json.loads((run/'spec.json').read_text());source=run/'source'
    for name,digest in spec['source_sha256'].items():
        if sha(source/name)!=digest:raise RuntimeError('Frozen source changed')
    for name,digest in spec['input_sha256'].items():
        if sha(name)!=digest:raise RuntimeError('Initialization input changed')
    import numpy as np
    import torch
    from nerfstudio.configs.method_configs import method_configs
    from nerfstudio.models.splatfacto import SplatfactoModel
    from nerfstudio.data.datamanagers.full_images_datamanager import FullImageDatamanager
    from fsgr.research.geometry_initialization import initialize_from_training_points,parameter_hashes
    method_configs['splatfacto'].pipeline.model.output_depth_during_training=False
    pack=Path(spec['pack']);transforms=json.loads((pack/'transforms.json').read_text())
    frames={Path(f['file_path']).stem:dict(transforms,**f) for f in transforms['frames']}
    expected={Path(name).stem for name in transforms['train_filenames']}
    prior=json.loads(Path(spec['point_cloud_provenance']).read_text())
    if not prior['training_only'] or {row['stem'] for row in prior['per_image']}!=expected:
        raise RuntimeError('Point cloud must derive from exactly the training images')
    index=json.loads(Path(spec['depth_cache_index']).read_text())
    if sha(spec['depth_cache_index'])!=prior['depth_cache_index_sha256'] or set(index['entries'])!=expected:
        raise RuntimeError('Derived prior provenance does not match training-only depth cache')
    with np.load(spec['point_cloud']) as data:xyz=data['xyz'].copy();rgb=data['rgb'].copy()
    original_dm=FullImageDatamanager.__init__;coordinates={}
    def capture_cameras(self,*a,**kw):
        original_dm(self,*a,**kw)
        cameras=self.train_dataset.cameras
        names=[Path(p).stem for p in self.train_dataset.image_filenames]
        actual=cameras.camera_to_worlds.detach().cpu().numpy()
        wanted=np.array([frames[stem]['transform_matrix'] for stem in names])[:,:3,:4]
        error=float(np.max(np.abs(actual-wanted)))
        if set(names)!=expected or error>1e-6:raise RuntimeError('Prior points and student camera coordinates differ')
        coordinates.update(training_stems=names,pose_max_absolute_error=error,training_only=True)
    FullImageDatamanager.__init__=capture_cameras
    native_initialization=json.loads(Path(spec['reference_initialization']).read_text())
    original_populate=SplatfactoModel.populate_modules;holder={};initial={}
    def populate(self):
        original_populate(self);holder['model']=self
        if parameter_hashes(self)!=native_initialization['parameters_sha256']:
            raise RuntimeError('Native initialization does not match the reference seed')
        if args.arm!='native_rgb':
            initial.update(initialize_from_training_points(self,xyz,rgb,spec['training_seed'],
                use_colors=args.arm=='prior_geometry_rgb'))
            self._initialization_mode=args.arm
        else:
            initial.update(initial_count=int(self.num_points),native_parameter_sha256=parameter_hashes(self),
                           initialized_parameter_sha256=parameter_hashes(self),changed_groups=[])
    SplatfactoModel.populate_modules=populate
    output=run/(('canary_' if args.canary else '')+args.arm);iterations=2200 if args.canary else 30000
    runner=source/'scripts/paper1_v2_run.py'
    sys.argv=[str(runner),'--pack',str(pack),'--output',str(output),'--renderer','splatfacto',
        '--track',spec['protocol'],'--pose-source','wriva','--seed',str(spec['training_seed']),
        '--iterations',str(iterations),'--execute','--skip-eval']
    runpy.run_path(str(runner),run_name='__main__')
    model=holder['model']
    if not coordinates or initial['initial_count']!=50000 or not all(torch.isfinite(v).all() for v in model.gauss_params.values()):
        raise RuntimeError('Geometry initialization control audit failed')
    audit=dict(arm=args.arm,canary=args.canary,iterations=iterations,initialization=initial,coordinates=coordinates,
        final_count=int(model.num_points),reporting_test_scored=False,geometry_loss=False,feature_loss=False,
        output_depth_during_training=model.config.output_depth_during_training,input_sha256=spec['input_sha256'],source_sha256=spec['source_sha256'])
    (output/'initialization_audit.json').write_text(json.dumps(audit,indent=2)+'\n')
    print('GEOMETRY_INITIALIZATION_COMPLETE',args.arm,flush=True)


if __name__=='__main__':main()
